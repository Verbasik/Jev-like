"""Verify BEV question normalization and reproducible evaluation splits."""

# Standard library
import json
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

# Third-party libraries
import numpy as np
from datasets import Dataset, disable_progress_bars

# Project modules
from jev_lora.config import RunConfig
from jev_lora.data import DatasetSplits, load_splits


def _write_split(
    directory: Path, split: str, states: list[str], questions: dict
) -> None:
    """
    Description:
    ---------------
        Write sample states and questions in the same Parquet shape as BEV
        Decision.

    Args:
    ---------------
        directory: Fixture root.
        split: Parquet split name.
        states: State values for the rows.
        questions: Question definitions shared by those rows.
    """
    payload = json.dumps(questions)
    files = directory / "data"
    files.mkdir(exist_ok=True)
    Dataset.from_dict(
        {
            "state": states,
            "domain": ["fixture"] * len(states),
            "questions_json": [payload] * len(states),
        }
    ).to_parquet(files / f"{split}.parquet")


class DatasetSplitTests(unittest.TestCase):
    """
    Description:
    ---------------
        Check split preparation using small Parquet fixtures.
    """

    directory: ClassVar[Path]
    splits: ClassVar[DatasetSplits]

    @classmethod
    def setUpClass(cls) -> None:
        """
        Description:
        ---------------
            Create deterministic Parquet fixtures and load the reference
            splits.
        """
        disable_progress_bars()
        cls.directory = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        )
        questions = {
            "choice": {
                "type": "choice",
                "label": "B",
                "criteria": {"B": "", "A": "Other"},
                "instructions": "Select an option.",
            },
            "noul": {
                "type": "noul",
                "label": True,
                "instructions": "Is it valid?",
            },
            "score": {
                "type": "score",
                "label": 0,
                "criteria": ["Low", "High"],
                "instructions": "Rate it.",
            },
        }
        _write_split(
            cls.directory,
            "train",
            [f"train state {i:02}" for i in range(20) for _ in range(12)],
            questions,
        )
        _write_split(
            cls.directory,
            "test",
            [f"test state {i:04}" for i in range(3_500)],
            questions,
        )
        cls.splits = load_splits(RunConfig(data_dir=cls.directory))

    def test_normalizes_questions_and_splits_by_state(self) -> None:
        """
        Description:
        ---------------
            Check question IDs, target indices, and state separation across
            splits.
        """
        splits = self.splits
        self.assertEqual(len(splits.train), 648)
        self.assertEqual(len(splits.validation), 72)
        self.assertEqual(len(splits.test), 10_500)
        self.assertEqual(
            list(splits.test["question_id"][:3]),
            ["test:0:0", "test:0:1", "test:0:2"],
        )
        self.assertEqual(
            list(splits.test["choices"][:3]),
            [["B", "A: Other"], ["No", "Yes"], ["0: Low", "1: High"]],
        )
        self.assertEqual(list(splits.test["target_idx"][:3]), [0, 1, 0])

        # Different questions can refer to the same state. Keep every
        # question for that state on the same side of the split.
        train_states = set(splits.train["state"])
        validation_states = set(splits.validation["state"])
        test_states = set(splits.test["state"])
        self.assertTrue(train_states.isdisjoint(validation_states))
        self.assertTrue(
            (train_states | validation_states).isdisjoint(test_states)
        )
        train_source_ids = set(splits.train["question_id"]) | set(
            splits.validation["question_id"]
        )
        self.assertEqual(
            train_source_ids,
            {
                f"train:{source}:{ordinal}"
                for source in range(240)
                for ordinal in range(3)
            },
        )

    def test_fixed_test_membership_matches_notebook_permutation(self) -> None:
        """
        Description:
        ---------------
            Compare fixed test IDs with the original notebook's seeded
            permutation.
        """
        splits = self.splits
        indices = np.random.default_rng(44).permutation(10_500)[:10_275]
        expected = {f"test:{i // 3}:{i % 3}" for i in indices}
        self.assertEqual(splits.fixed_test_ids, expected)
        self.assertEqual(
            splits.manifest["splits"]["fixed_test"]["count"], len(expected)
        )

    def test_seed_only_changes_training_order(self) -> None:
        """
        Description:
        ---------------
            Check that changing the training seed keeps evaluation membership
            fixed.
        """
        splits = self.splits
        changed = load_splits(RunConfig(data_dir=self.directory, seed=7))
        self.assertNotEqual(
            list(changed.train["question_id"]),
            list(splits.train["question_id"]),
        )
        self.assertEqual(
            set(changed.train["question_id"]), set(splits.train["question_id"])
        )
        self.assertEqual(
            list(changed.validation["question_id"]),
            list(splits.validation["question_id"]),
        )
        self.assertEqual(changed.fixed_test_ids, splits.fixed_test_ids)
        self.assertEqual(
            changed.manifest["splits"]["test"],
            splits.manifest["splits"]["test"],
        )

    def test_smoke_uses_prefixes_and_intersects_fixed_test(self) -> None:
        """
        Description:
        ---------------
            Check smoke limits and the fixed test membership within the
            shortened split.
        """
        splits = self.splits
        smoke = load_splits(RunConfig(data_dir=self.directory, smoke=True))
        for name, count in (("train", 128), ("validation", 64), ("test", 128)):
            self.assertEqual(
                list(getattr(smoke, name)["question_id"]),
                list(getattr(splits, name)["question_id"][:count]),
            )
        self.assertEqual(
            smoke.fixed_test_ids,
            splits.fixed_test_ids.intersection(smoke.test["question_id"]),
        )

    def test_rejects_states_shared_between_official_splits(self) -> None:
        """
        Description:
        ---------------
            Check that shared source states are rejected before question
            expansion.
        """
        questions = {
            "q": {
                "type": "noul",
                "label": True,
                "instructions": "Is it valid?",
            }
        }
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            _write_split(directory, "train", ["one", "two"], questions)
            _write_split(directory, "test", ["one"], questions)
            with self.assertRaises(ValueError):
                load_splits(RunConfig(data_dir=directory))

    def test_rejects_non_boolean_noul_label(self) -> None:
        """
        Description:
        ---------------
            Check that a non-boolean noul label is rejected.
        """
        questions = {
            "q": {"type": "noul", "label": 1, "instructions": "Is it valid?"}
        }
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            _write_split(directory, "train", ["one", "two"], questions)
            _write_split(directory, "test", ["three"], questions)
            with self.assertRaises(ValueError):
                load_splits(RunConfig(data_dir=directory))
