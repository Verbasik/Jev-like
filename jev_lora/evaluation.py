"""Measure model quality, calibration, and sensitivity to option order."""

# Future annotations
from __future__ import annotations

# Standard library
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

# Third-party libraries
import torch
import torch.nn.functional as F

# Project modules
from .batching import (
    TokenizedQuestion,
    collate,
    make_groups,
    prepare_questions,
)
from .config import RunConfig
from .data import TASK_IDS
from .model import JevLoRA

# Imports used only for type checking
if TYPE_CHECKING:
    # Third-party libraries
    from datasets import Dataset
    from transformers import PreTrainedTokenizerBase


@dataclass
class MetricTotals:
    """
    Description:
    ---------------
        Accumulate prediction metrics and calibration counts for one group.
    """

    count: int = 0
    correct: int = 0
    loss: float = 0.0
    brier: float = 0.0
    confidence: float = 0.0
    # Match the notebook's ten equal-width intervals. Each row accumulates
    # the number of predictions, correct answers, and confidence sum.
    bins: list[list] = field(
        default_factory=lambda: [[0, 0, 0.0] for _ in range(10)]
    )

    def add(
        self, loss: float, hit: bool, confidence: float, brier: float
    ) -> None:
        """
        Description:
        ---------------
            Accumulate one prediction and the statistics for its confidence
            interval.

        Args:
        ---------------
            loss: Negative log probability of the target.
            hit: Whether the prediction was correct.
            confidence: Probability of the selected option.
            brier: Squared probability error summed over options.
        """
        self.count += 1
        self.correct += hit
        self.loss += loss
        self.brier += brier
        self.confidence += confidence
        # Treat the right endpoint as part of the last bin.
        bucket = self.bins[max(0, math.ceil(confidence * 10) - 1)]
        bucket[0] += 1
        bucket[1] += hit
        bucket[2] += confidence

    def summary(self) -> dict:
        """
        Description:
        ---------------
            Convert accumulated sums to per-question metrics and calibration
            intervals.

        Returns:
        ---------------
            Counts, accuracy, loss, Brier score, confidence, ECE, and interval
            statistics.

        Raises:
        ---------------
            ValueError: No predictions were accumulated.

        Examples:
        ---------------
            >>> totals = MetricTotals()
            >>> totals.add(0.1, True, 0.9, 0.02)
            >>> totals.summary()["accuracy"]
            1.0
        """
        if not self.count:
            raise ValueError("Cannot evaluate an empty split.")
        calibration = [
            {
                "count": n,
                "accuracy": correct / n if n else None,
                "mean_confidence": confidence / n if n else None,
            }
            for n, correct, confidence in self.bins
        ]
        return {
            "count": self.count,
            "correct": self.correct,
            "loss": self.loss / self.count,
            "accuracy": self.correct / self.count,
            "brier": self.brier / self.count,
            "mean_confidence": self.confidence / self.count,
            "ece": sum(abs(c - s) for _, c, s in self.bins) / self.count,
            "calibration_bins": calibration,
        }


@torch.inference_mode()
def evaluate(
    model: JevLoRA,
    records: list[TokenizedQuestion],
    config: RunConfig,
    *,
    pad_id: int,
    device: torch.device,
    fixed_test_ids: frozenset[str] | None = None,
) -> dict:
    """
    Description:
    ---------------
        Score every question and accumulate the fixed test subset during the
        same pass.

    Args:
    ---------------
        model: Model to run in evaluation mode.
        records: Prepared questions for one split.
        config: Batch sizes and attention budget.
        pad_id: Padding token ID.
        device: Inference device.
        fixed_test_ids: Optional question IDs for the nested test subset.

    Returns:
    ---------------
        Overall metrics and breakdowns by task, domain, and optional fixed
        subset.

    Raises:
    ---------------
        RuntimeError: The observed question counts do not match the supplied
            split.
    """
    model.eval()
    totals: defaultdict[str, MetricTotals] = defaultdict(MetricTotals)
    for microbatches in make_groups(records, config):
        for records_batch in microbatches:
            batch = collate(records_batch, pad_id=pad_id, device=device)
            logits = model(batch)
            probabilities = logits.softmax(dim=-1)
            confidence, predictions = probabilities.max(dim=-1)
            losses = F.cross_entropy(logits, batch.targets, reduction="none")
            labels = F.one_hot(batch.targets, num_classes=logits.size(1))
            brier = (probabilities - labels).square().sum(dim=-1)
            # Transfer statistics together to avoid syncing for each question.
            scores = torch.stack(
                (losses, predictions.eq(batch.targets), confidence, brier),
                dim=-1,
            ).tolist()
            for row, (loss, hit, probability, brier_score) in zip(
                records_batch, scores, strict=True
            ):
                values = (loss, bool(hit), probability, brier_score)
                task = f"task/{row.task}"
                domain = f"domain/{row.domain}"
                for key in ("overall", task, domain):
                    totals[key].add(*values)
                # Record both test cohorts from the same logits.
                if (
                    fixed_test_ids is not None
                    and row.question_id in fixed_test_ids
                ):
                    for key in ("overall", task, domain):
                        totals[f"fixed/{key}"].add(*values)

    if totals["overall"].count != len(records):
        raise RuntimeError("Evaluation did not visit every question.")
    if fixed_test_ids is not None and totals["fixed/overall"].count != len(
        fixed_test_ids
    ):
        raise RuntimeError("Evaluation did not cover the fixed test subset.")
    return {key: value.summary() for key, value in sorted(totals.items())}


@torch.inference_mode()
def check_permutations(
    model: JevLoRA,
    validation: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    config: RunConfig,
    *,
    pad_id: int,
    device: torch.device,
) -> dict:
    """
    Description:
    ---------------
        Reverse answer options on a validation sample and compare aligned
        probabilities.

    Args:
    ---------------
        model: Model to run in evaluation mode.
        validation: Normalized validation questions.
        tokenizer: Tokenizer to encode both option orders.
        config: Settings that determine the numeric tolerance.
        pad_id: Padding token ID.
        device: Inference device.

    Returns:
    ---------------
        Counts, answer changes, largest probability shift, tolerance, and pass
        status.
    """
    model.eval()
    tested: Counter[str] = Counter()
    changed: Counter[str] = Counter()
    max_delta = 0.0
    per_task = 8
    for row in validation:
        task = row["task_type"]
        options = row["choices"]
        if tested[task] == per_task or len(options) < 2:
            continue
        target = row["target_idx"]
        # Keep the target attached to the same option after reversing the
        # order.
        reversed_row = {
            **row,
            "choices": options[::-1],
            "target_idx": len(options) - 1 - target,
        }
        pair = prepare_questions([row, reversed_row], tokenizer)
        batch = collate(pair, pad_id=pad_id, device=device)
        before, after = model(batch).softmax(dim=-1)
        max_delta = max(max_delta, (before - after.flip(0)).abs().max().item())
        changed[task] += (
            before.argmax().item() != len(options) - 1 - after.argmax().item()
        )
        tested[task] += 1
        if sum(tested.values()) == per_task * len(TASK_IDS):
            break

    # BF16 can produce larger rounding shifts when the accumulation order
    # changes.
    tolerance = 0.02 if config.dtype == "bf16" else 0.001
    return {
        "examples": dict(tested),
        "changed_answers": dict(changed),
        "max_probability_delta": max_delta,
        "tolerance": tolerance,
        "passed": all(tested[task] == per_task for task in TASK_IDS)
        and max_delta <= tolerance,
    }
