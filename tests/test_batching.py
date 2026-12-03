"""Check option ordering, attention masks, padding, and microbatch coverage."""

# Standard library
import unittest
from types import SimpleNamespace
from typing import Any

# Third-party libraries
import torch

# Project modules
from jev_lora.batching import collate, make_groups, prepare_questions
from jev_lora.model import ChoiceHead


class TinyTokenizer:
    """
    Description:
    ---------------
        Return repeatable IDs with multi-token delimiters.
    """

    delimiters = {
        "<option>": [91],
        "</option>": [92, 93],
        "The answer is:": [94, 95],
    }

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """
        Description:
        ---------------
            Encode predictable fixture tokens and multi-token delimiters.

        Args:
        ---------------
            text: Fixture text or delimiter.
            add_special_tokens: Must be False for notebook-format prompts.

        Returns:
        ---------------
            A fresh list of token IDs.

        Raises:
        ---------------
            AssertionError: The caller requests extra special tokens.
        """
        if add_special_tokens:
            raise AssertionError("Tokens must use the notebook prompt format.")
        if text in self.delimiters:
            return self.delimiters[text].copy()
        return [ord(word[0]) for word in text.split()]


def question(
    question_id: str, choices: list[str], target: int = 0
) -> dict[str, Any]:
    """
    Description:
    ---------------
        Construct a normalized fixture row for a choice question.

    Args:
    ---------------
        question_id: Stable identifier.
        choices: Available answers in display order.
        target: Index of the expected answer.

    Returns:
    ---------------
        A question row ready for tokenization.
    """
    return {
        "question_id": question_id,
        "task_type": "choice",
        "domain": "fixture",
        "instructions": "Pick an option.",
        "state": "There are two groups.",
        "choices": choices,
        "target_idx": target,
    }


class BatchingTests(unittest.TestCase):
    """
    Description:
    ---------------
        Check the observable behavior of masks, grouping, and option scoring.
    """

    def setUp(self) -> None:
        """
        Description:
        ---------------
            Create a CPU tokenizer fixture for each test.
        """
        # The fixture only implements the tokenizer method we exercise.
        self.tokenizer: Any = TinyTokenizer()
        self.device = torch.device("cpu")

    def test_padding_and_attention(self) -> None:
        """
        Description:
        ---------------
            Check shared positions, valid keys, and isolation of padding.
        """
        records = prepare_questions(
            [
                question(
                    "one", ["red", "bright blue", "green green green"], 1
                ),
                question("two", ["a", "b"], 0),
            ],
            self.tokenizer,
        )
        batch = collate(records, pad_id=0, device=self.device)
        first, second = records
        a, b = first.question_stop, first.choice_stops[0]
        self.assertEqual(batch.position_ids[0, a], batch.position_ids[0, b])
        self.assertEqual(batch.targets.tolist(), [1, 0])
        self.assertEqual(
            batch.choice_mask.tolist(),
            [[True, True, True], [True, True, False]],
        )
        self.assertEqual(
            batch.input_ids[0, batch.choice_indices[0, 1]].item(), ord("b")
        )

        first_mask = batch.attention_mask[0, 0]
        self.assertTrue(first_mask[b, :a].all())
        self.assertFalse(first_mask[b, a:b].any())
        self.assertFalse(first_mask[a, a + 1])
        self.assertTrue(first_mask[first.answer_index, :].all())

        second_length = len(second.input_ids)
        second_mask = batch.attention_mask[1, 0]
        self.assertFalse(second_mask[:second_length, second_length:].any())
        self.assertFalse(second_mask[second_length:, :second_length].any())
        expected_padding = torch.eye(
            len(first.input_ids) - second_length, dtype=torch.bool
        )
        self.assertTrue(
            torch.equal(
                second_mask[second_length:, second_length:], expected_padding
            )
        )

    def test_reordering_options_permutes_tokens_positions_and_attention(
        self,
    ) -> None:
        """
        Description:
        ---------------
            Verify that swapping options permutes tokens, positions, and
            attention consistently.
        """
        original, reordered = prepare_questions(
            [
                question("same", ["red", "bright blue"], 0),
                question("same", ["bright blue", "red"], 1),
            ],
            self.tokenizer,
        )
        start = original.question_stop
        middle, end = original.choice_stops
        permutation = [
            *range(start),
            *range(middle, end),
            *range(start, middle),
            *range(end, len(original.input_ids)),
        ]
        batch = collate([original, reordered], pad_id=0, device=self.device)
        before, after = batch.input_ids
        self.assertTrue(torch.equal(before[permutation], after))
        before, after = batch.position_ids
        self.assertTrue(torch.equal(before[permutation], after))
        before, after = batch.attention_mask[:, 0]
        self.assertTrue(
            torch.equal(before[permutation][:, permutation], after)
        )

    def test_microbatch_limits_and_training_coverage(self) -> None:
        """
        Description:
        ---------------
            Check reproducible grouping, attention limits, and coverage of all
            questions.
        """
        records = prepare_questions(
            [question(str(i), ["red " * (1 + i), "blue"]) for i in range(7)],
            self.tokenizer,
        )
        budget = 2 * len(records[1].input_ids) ** 2
        # Grouping only needs the four settings used in this fixture.
        config: Any = SimpleNamespace(
            seed=42,
            effective_batch_size=3,
            microbatch_size=2,
            attention_budget=budget,
        )
        groups = list(make_groups(records, config, epoch=1))
        self.assertEqual(groups, list(make_groups(records, config, epoch=1)))
        self.assertEqual([sum(map(len, group)) for group in groups], [3, 3, 1])
        processed = [
            row for group in groups for chunk in group for row in chunk
        ]
        self.assertCountEqual(
            [row.question_id for row in processed],
            [row.question_id for row in records],
        )
        for batch in (batch for group in groups for batch in group):
            self.assertLessEqual(len(batch), config.microbatch_size)
            if len(batch) > 1:
                self.assertLessEqual(
                    len(batch) * max(len(row.input_ids) for row in batch) ** 2,
                    budget,
                )

        (eval_group,) = make_groups(records, config)
        self.assertEqual(
            [len(batch) for batch in eval_group], [2, 1, 1, 1, 1, 1]
        )

    def test_head_scores_follow_options_and_ignore_padding(self) -> None:
        """
        Description:
        ---------------
            Verify that logits follow the options and ignore extra padded
            entries.
        """
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            head = ChoiceHead(
                hidden_dim=12, new_dim=8, num_layers=2, num_task_types=3
            )
            choices = torch.randn(1, 3, 12)
            answer = torch.randn(1, 12)
            valid = torch.tensor([[True, True, False]])
            tasks = torch.tensor([1])
            before = head(choices, answer, valid, tasks)
            after = head(choices[:, [1, 0, 2]], answer, valid, tasks)
            without_pad = head(choices[:, :2], answer, valid[:, :2], tasks)

        torch.testing.assert_close(before[:, [1, 0, 2]], after)
        torch.testing.assert_close(before[:, :2], without_pad)
        self.assertTrue(torch.isneginf(before[0, 2]))
