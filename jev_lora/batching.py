"""Tokenize questions and build microbatches with block attention masks."""

# Future annotations
from __future__ import annotations

# Standard library
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from random import Random
from typing import TYPE_CHECKING, Any

# Third-party libraries
import torch

# Project modules
from .data import TASK_HINTS, TASK_IDS

# Imports used only for type checking
if TYPE_CHECKING:
    # Third-party libraries
    from transformers import PreTrainedTokenizerBase

    # Project modules
    from .config import RunConfig


@dataclass(frozen=True, slots=True)
class TokenizedQuestion:
    """
    Description:
    ---------------
        Hold reusable token and position IDs, option boundaries, and a label.
    """

    question_id: str
    task: str
    domain: str
    target: int
    input_ids: list[int]
    position_ids: list[int]
    question_stop: int
    choice_stops: list[int]
    choice_indices: list[int]
    answer_index: int


@dataclass(frozen=True, slots=True)
class Batch:
    """
    Description:
    ---------------
        Hold padded input tensors and the indices needed by the decision head.
    """

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    attention_mask: torch.Tensor
    choice_indices: torch.Tensor
    answer_indices: torch.Tensor
    choice_mask: torch.Tensor
    task_types: torch.Tensor
    targets: torch.Tensor


def prepare_questions(
    questions: Iterable[dict[str, Any]], tokenizer: PreTrainedTokenizerBase
) -> list[TokenizedQuestion]:
    """
    Description:
    ---------------
        Encode the question, option blocks, and answer prompt with shared
        option positions.

    Args:
    ---------------
        questions: Rows with text, options, question IDs, task and domain
            labels, and targets.
        tokenizer: Tokenizer for the configured Qwen3 model.

    Returns:
    ---------------
        Prepared questions in input order.
    """
    opening = tokenizer.encode("<option>", add_special_tokens=False)
    closing = tokenizer.encode("</option>", add_special_tokens=False)
    answer = tokenizer.encode("The answer is:", add_special_tokens=False)
    records = []
    for row in questions:
        task = row["task_type"]
        prompt = (
            f"{TASK_HINTS[task]}\nQuestion: {row['instructions']}\n\n"
            f"{row['state']}\n"
        )
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        question_stop = len(tokens)
        positions = list(range(question_stop))
        choice_stops = []
        choice_indices = []
        max_choice_length = 0

        for choice in row["choices"]:
            choice_tokens = tokenizer.encode(choice, add_special_tokens=False)
            block = opening + choice_tokens + closing
            tokens.extend(block)
            choice_stops.append(len(tokens))
            choice_indices.append(len(tokens) - len(closing) - 1)
            positions.extend(range(question_stop, question_stop + len(block)))
            max_choice_length = max(max_choice_length, len(block))

        answer_start = question_stop + max_choice_length
        tokens.extend(answer)
        positions.extend(range(answer_start, answer_start + len(answer)))
        records.append(
            TokenizedQuestion(
                question_id=row["question_id"],
                task=task,
                domain=row["domain"],
                target=row["target_idx"],
                input_ids=tokens,
                position_ids=positions,
                question_stop=question_stop,
                choice_stops=choice_stops,
                choice_indices=choice_indices,
                answer_index=len(tokens) - 1,
            )
        )
    return records


def make_groups(
    records: Sequence[TokenizedQuestion],
    config: RunConfig,
    *,
    epoch: int | None = None,
) -> Iterator[list[list[TokenizedQuestion]]]:
    """
    Description:
    ---------------
        Group questions by length to limit padding and the cost of the
        attention mask.

    Args:
    ---------------
        records: Tokenized questions to visit once.
        config: Batch sizes, mask budget, and shuffle seed.
        epoch: The epoch for deterministic shuffling, or None for evaluation.

    Returns:
    ---------------
        An iterator of groups. During training each group drives one optimizer
        step.
    """
    order = list(range(len(records)))
    group_size = 512
    if epoch is not None:
        Random(config.seed + epoch).shuffle(order)
        group_size = config.effective_batch_size

    for start in range(0, len(order), group_size):
        group = sorted(
            (records[index] for index in order[start : start + group_size]),
            key=lambda row: len(row.input_ids),
        )
        batches = []
        batch: list[TokenizedQuestion] = []
        for record in group:
            # The incoming question is longest and sets the padded width.
            area = (len(batch) + 1) * len(record.input_ids) ** 2
            if batch and (
                len(batch) >= config.microbatch_size
                or area > config.attention_budget
            ):
                batches.append(batch)
                batch = []
            batch.append(record)
        if batch:
            batches.append(batch)
        yield batches


def collate(
    records: Sequence[TokenizedQuestion], *, pad_id: int, device: torch.device
) -> Batch:
    """
    Description:
    ---------------
        Pad a microbatch and build the boolean SDPA attention mask.

    Args:
    ---------------
        records: Nonempty sequence of tokenized questions.
        pad_id: Token ID for padded positions.
        device: Device that receives the tensors.

    Returns:
    ---------------
        Model inputs, attention and option masks, read indices, task IDs, and
        targets.
    """
    length = max(len(row.input_ids) for row in records)
    choices = max(len(row.choice_indices) for row in records)
    size = len(records)
    input_ids = torch.full((size, length), pad_id, dtype=torch.long)
    position_ids = torch.zeros_like(input_ids)
    attention_mask = torch.zeros((size, 1, length, length), dtype=torch.bool)
    choice_mask = torch.zeros((size, choices), dtype=torch.bool)
    choice_indices = torch.zeros((size, choices), dtype=torch.long)
    answer_indices = torch.empty(size, dtype=torch.long)
    causal = torch.ones((length, length), dtype=torch.bool).tril_()

    for index, record in enumerate(records):
        row_length = len(record.input_ids)
        count = len(record.choice_indices)
        input_ids[index, :row_length] = torch.tensor(record.input_ids)
        position_ids[index, :row_length] = torch.tensor(record.position_ids)

        allowed = attention_mask[index, 0]
        allowed[:row_length, :row_length] = causal[:row_length, :row_length]
        choice_start = record.question_stop
        for choice_stop in record.choice_stops:
            allowed[
                choice_start:choice_stop, record.question_stop : choice_start
            ] = False
            choice_start = choice_stop
        allowed.diagonal()[row_length:] = True

        choice_mask[index, :count] = True
        choice_indices[index, :count] = torch.tensor(record.choice_indices)
        answer_indices[index] = record.answer_index

    return Batch(
        input_ids=input_ids.to(device),
        position_ids=position_ids.to(device),
        attention_mask=attention_mask.to(device),
        choice_indices=choice_indices.to(device),
        answer_indices=answer_indices.to(device),
        choice_mask=choice_mask.to(device),
        task_types=torch.tensor(
            [TASK_IDS[row.task] for row in records], device=device
        ),
        targets=torch.tensor([row.target for row in records], device=device),
    )
