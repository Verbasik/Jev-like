"""Train Jev-LoRA and choose its checkpoint using validation metrics."""

# Standard library
import math
from pathlib import Path
from time import perf_counter
from typing import Any

# Third-party libraries
import torch
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup

# Project modules
from .batching import TokenizedQuestion, collate, make_groups
from .checkpoint import (
    load_checkpoint,
    model_weights,
    random_state,
    restore_random_state,
    restore_weights,
    save_checkpoint,
    write_json,
)
from .config import RunConfig
from .evaluation import evaluate
from .model import JevLoRA


def train(
    model: JevLoRA,
    train_records: list[TokenizedQuestion],
    val_records: list[TokenizedQuestion],
    config: RunConfig,
    run_dir: Path,
    *,
    pad_id: int,
    device: torch.device,
    resume: bool = False,
) -> None:
    """
    Description:
    ---------------
        Train LoRA and the head, evaluate each epoch, and persist the best and
        latest states.

    Args:
    ---------------
        model: Initialized Jev-LoRA model.
        train_records: Tokenized training questions.
        val_records: Tokenized validation questions.
        config: Batch and optimization settings.
        run_dir: Destination for checkpoints and history.
        pad_id: Padding token ID.
        device: Training device.
        resume: Whether to restore the previous epoch before training.

    Raises:
    ---------------
        RuntimeError: Gradients fail to reach trainable weights or batching
            drops questions.
    """
    head_params = list(model.head.parameters())
    lora_params = [
        param for param in model.backbone.parameters() if param.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": config.head_lr},
            {"params": lora_params, "lr": config.lora_lr},
        ],
        fused=device.type == "cuda",
    )
    params = head_params + lora_params
    # The scheduler counts groups of microbatches, one step per optimizer
    # update.
    steps_per_epoch = math.ceil(
        len(train_records) / config.effective_batch_size
    )
    steps = config.epochs * steps_per_epoch
    # Keep the notebook's 5% warmup and cosine decay for comparable runs.
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, math.ceil(steps * 0.05), steps
    )

    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    best: Any = None
    history = []
    first_epoch = 1
    if resume:
        state = load_checkpoint(last_path)
        restore_weights(model, state["current"]["weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        # Restore dropout generators after model and optimizer setup.
        restore_random_state(state["rng"], device)
        first_epoch = state["current"]["epoch"] + 1
        history = state["history"]
        best = state["best"]
        # The resumable state keeps the best snapshot through interruption.
        if best is not None:
            save_checkpoint(best_path, best)
        write_json(run_dir / "history.json", history)
        del state
    else:
        # Record epoch zero so interruption before the first save remains
        # recoverable.
        save_checkpoint(
            last_path,
            {
                "current": {"epoch": 0, "weights": model_weights(model)},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": random_state(device),
                "history": history,
                "best": None,
            },
        )

    for epoch in range(first_epoch, config.epochs + 1):
        started = perf_counter()
        model.train()
        seen = 0
        totals = torch.zeros(2, device=device)
        for step, microbatches in enumerate(
            make_groups(train_records, config, epoch=epoch), 1
        ):
            optimizer.zero_grad(set_to_none=True)
            group_size = sum(map(len, microbatches))
            for records in microbatches:
                batch = collate(records, pad_id=pad_id, device=device)
                logits = model(batch)
                loss = F.cross_entropy(logits, batch.targets, reduction="sum")
                # Normalize by group size so each question has equal weight.
                (loss / group_size).backward()
                totals[0] += loss.detach()
                totals[1] += (
                    logits.detach().argmax(dim=-1).eq(batch.targets).sum()
                )

            if epoch == 1 and step == 1:
                if any(weight.grad is None for weight in params) or not any(
                    (
                        weight.grad.count_nonzero()  # type: ignore[union-attr]
                    ).item()
                    for weight in lora_params
                ):
                    raise RuntimeError(
                        "The training loss did not reach the head "
                        "and LoRA adapters."
                    )
            torch.nn.utils.clip_grad_norm_(
                params, 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            seen += group_size
            if step == 1 or step % 50 == 0 or seen == len(train_records):
                loss_sum, correct = totals.tolist()
                print(
                    f"Epoch {epoch}/{config.epochs} | "
                    f"{seen:,}/{len(train_records):,} | "
                    f"loss={loss_sum / seen:.4f}, "
                    f"accuracy={correct / seen:.2%} | "
                    f"{perf_counter() - started:.1f} s",
                    flush=True,
                )
        if seen != len(train_records) or step != steps_per_epoch:
            raise RuntimeError(
                "Training did not visit every question "
                "in the expected number of steps."
            )

        # Only validation participates in checkpoint selection.
        validation = evaluate(
            model, val_records, config, pad_id=pad_id, device=device
        )["overall"]
        loss_sum, correct = totals.tolist()
        history.append(
            {
                "epoch": epoch,
                "train_online": {
                    "count": seen,
                    "loss": loss_sum / seen,
                    "accuracy": correct / seen,
                },
                "validation": validation,
            }
        )
        # Negating loss lets lower loss break ties in validation accuracy.
        score = (validation["accuracy"], -validation["loss"])
        improved = best is None or score > tuple(best["score"])
        current: dict[str, Any] = {
            "epoch": epoch,
            "weights": model_weights(model),
        }
        if improved:
            best = {
                **current["weights"],
                "epoch": epoch,
                "validation": validation,
                "score": score,
            }

        # Publish the resume file first so an interruption can be recovered.
        save_checkpoint(
            last_path,
            {
                "current": current,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": random_state(device),
                "history": history,
                "best": best,
            },
        )
        if improved:
            save_checkpoint(best_path, best)
        write_json(run_dir / "history.json", history)
        print(
            f"Epoch {epoch} saved | validation loss={validation['loss']:.4f}, "
            f"accuracy={validation['accuracy']:.2%} | "
            f"best epoch={best['epoch']}",
            flush=True,
        )
