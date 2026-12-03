"""Verify checkpoint recovery and continued training at epoch boundaries."""

# Standard library
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

# Third-party libraries
import torch
from peft import LoraConfig, get_peft_model
from torch import nn

# Project modules
from jev_lora.batching import Batch, TokenizedQuestion, collate
from jev_lora.checkpoint import atomic_file, load_checkpoint, restore_weights
from jev_lora.config import RunConfig
from jev_lora.train import train


class SmallDecisionModel(nn.Module):
    """
    Description:
    ---------------
        Provide real PEFT weights and dropout without a pretrained download.
    """

    def __init__(self) -> None:
        """
        Description:
        ---------------
            Build a seeded PEFT fixture with trainable adapters and a head.
        """
        super().__init__()
        torch.manual_seed(23)
        self.backbone = get_peft_model(
            nn.Sequential(nn.Linear(2, 2)),
            LoraConfig(
                r=2, lora_alpha=4, lora_dropout=0.1, target_modules=["0"]
            ),
        )
        self.head = nn.Linear(2, 2)

    def forward(self, batch: Batch) -> torch.Tensor:
        """
        Description:
        ---------------
            Compute fixture logits from the first two token IDs.

        Args:
        ---------------
            batch: Padded fixture batch.

        Returns:
        ---------------
            Two answer logits per question.
        """
        inputs = batch.input_ids[:, :2].float()
        return self.head(self.backbone(inputs))


class ResumeTests(unittest.TestCase):
    """
    Description:
    ---------------
        Check that resume and atomic writes preserve completed work.
    """

    def test_interrupted_and_resumed_run_matches_uninterrupted_run(
        self,
    ) -> None:
        """
        Description:
        ---------------
            Verify that replaying an interrupted epoch yields the same
            predictions and history.
        """
        config = RunConfig(
            epochs=3, effective_batch_size=3, microbatch_size=2, dtype="fp32"
        )
        device = torch.device("cpu")
        rows = [
            TokenizedQuestion(
                question_id=f"train:{i}",
                task="noul",
                domain="fixture",
                target=i % 2,
                input_ids=[i % 3 + 1, 2, 3, 4],
                position_ids=[0, 1, 1, 2],
                question_stop=1,
                choice_stops=[2, 3],
                choice_indices=[1, 2],
                answer_index=3,
            )
            for i in range(5)
        ]
        val = rows[-2:]
        kwargs: dict[str, Any] = {"pad_id": 0, "device": device}
        with tempfile.TemporaryDirectory() as work:
            full = Path(work) / "complete"
            resumed = Path(work) / "resumed"
            full.mkdir()
            resumed.mkdir()
            # The PEFT fixture exposes the same training attributes.
            train(
                SmallDecisionModel(),  # type: ignore[arg-type]
                rows,
                val,
                config,
                full,
                **kwargs,
            )
            with patch(
                "jev_lora.train.evaluate", side_effect=KeyboardInterrupt
            ):
                # Interrupt after optimizer updates but before the epoch save.
                with self.assertRaises(KeyboardInterrupt):
                    train(
                        SmallDecisionModel(),  # type: ignore[arg-type]
                        rows,
                        val,
                        config,
                        resumed,
                        **kwargs,
                    )
            self.assertEqual(
                load_checkpoint(resumed / "last.pt")["current"]["epoch"], 0
            )

            train(
                SmallDecisionModel(),  # type: ignore[arg-type]
                rows,
                val,
                config,
                resumed,
                resume=True,
                **kwargs,
            )
            complete_state = load_checkpoint(full / "last.pt")
            recovered_state = load_checkpoint(resumed / "last.pt")
            self.assertEqual(
                recovered_state["current"]["epoch"], config.epochs
            )
            self.assertEqual(
                recovered_state["history"], complete_state["history"]
            )
            self.assertEqual(
                recovered_state["scheduler"], complete_state["scheduler"]
            )

            for filename in ("last.pt", "best.pt"):
                expected = load_checkpoint(full / filename)
                actual = load_checkpoint(resumed / filename)
                if filename == "last.pt":
                    expected, actual = expected["current"], actual["current"]
                self.assertEqual(actual["epoch"], expected["epoch"])
                original: Any = SmallDecisionModel().eval()
                restored: Any = SmallDecisionModel().eval()
                restore_weights(original, expected.get("weights", expected))
                restore_weights(restored, actual.get("weights", actual))
                with torch.inference_mode():
                    batch = collate(val, **kwargs)
                    torch.testing.assert_close(
                        restored(batch), original(batch), atol=0, rtol=0
                    )

    def test_failed_write_preserves_previous_checkpoint(self) -> None:
        """
        Description:
        ---------------
            Verify that a failed write preserves the last published bytes.
        """
        with tempfile.TemporaryDirectory() as work:
            checkpoint = Path(work) / "last.pt"
            checkpoint.write_bytes(b"completed epoch")
            with (
                self.assertRaises(InterruptedError),
                atomic_file(checkpoint) as stream,
            ):
                stream.write(b"partial epoch")
                raise InterruptedError
            self.assertEqual(checkpoint.read_bytes(), b"completed epoch")
            self.assertEqual(list(Path(work).iterdir()), [checkpoint])
