"""Save model weights and resume training from a completed epoch."""

# Future annotations
from __future__ import annotations

# Standard library
import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, BinaryIO

# Third-party libraries
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict

# Imports used only for type checking
if TYPE_CHECKING:
    # Project modules
    from .model import JevLoRA


@contextmanager
def run_lock(run_dir: Path) -> Iterator[None]:
    """
    Description:
    ---------------
        Hold an exclusive lock while a process writes to a run directory.

    Args:
    ---------------
        run_dir: Existing directory containing run artifacts.

    Returns:
    ---------------
        A context manager that holds the lock until the caller leaves.

    Raises:
    ---------------
        RuntimeError: Another process already holds the run lock.
    """
    with (run_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Run directory is already in use: {run_dir}"
            ) from exc
        yield


@contextmanager
def atomic_file(path: Path) -> Iterator[BinaryIO]:
    """
    Description:
    ---------------
        Write a replacement file beside the old file and publish it after
        flushing.

    Args:
    ---------------
        path: Destination whose parent directory already exists.

    Returns:
    ---------------
        A context manager that yields the temporary binary stream.

    Raises:
    ---------------
        OSError: Writing, flushing, or replacing the destination fails.
    """
    temporary = NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False
    )
    try:
        with temporary as file:
            # The wrapper delegates binary I/O to its underlying stream.
            yield file  # type: ignore[misc]
            file.flush()
            os.fsync(file.fileno())
        # Publish only after a complete archive has reached the temporary file.
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    """
    Description:
    ---------------
        Write a JSON artifact through an atomic file replacement.

    Args:
    ---------------
        path: Destination for the JSON document.
        value: JSON-serializable content.

    Raises:
    ---------------
        ValueError: The value contains a nonfinite number.
    """
    with atomic_file(path) as file:
        file.write(
            (json.dumps(value, indent=2, allow_nan=False) + "\n").encode(
                "utf-8"
            )
        )


def model_weights(model: JevLoRA) -> dict[str, dict[str, torch.Tensor]]:
    """
    Description:
    ---------------
        Capture independent CPU copies of the adapter and decision-head
        weights.

    Args:
    ---------------
        model: Model with a PEFT backbone and a decision head.

    Returns:
    ---------------
        The adapter and head state dictionaries.
    """
    return {
        component: {
            key: value.detach().to("cpu", copy=True)
            for key, value in state.items()
        }
        for component, state in (
            ("adapter", get_peft_model_state_dict(model.backbone)),
            ("head", model.head.state_dict()),
        )
    }


def restore_weights(model: JevLoRA, weights: dict[str, Any]) -> None:
    """
    Description:
    ---------------
        Load adapter and decision-head weights into an existing model.

    Args:
    ---------------
        model: Model built with the checkpoint architecture.
        weights: Saved adapter and head states.

    Raises:
    ---------------
        ValueError: The stored adapter keys do not match the model.
    """
    # PEFT also manages frozen backbone keys. Compare only the exported adapter
    # keys.
    expected = get_peft_model_state_dict(model.backbone).keys()
    if expected != weights["adapter"].keys():
        raise ValueError(
            "The adapter keys are incompatible with this Qwen3 model."
        )
    # PEFT returns the missing and unexpected keys of a state load.
    result: Any = set_peft_model_state_dict(model.backbone, weights["adapter"])
    if result.unexpected_keys or any(
        "lora_" in key for key in result.missing_keys
    ):
        raise ValueError("Could not restore all LoRA adapter weights.")
    model.head.load_state_dict(weights["head"], strict=True)


def save_checkpoint(path: Path, state: dict) -> None:
    """
    Description:
    ---------------
        Save a checkpoint without exposing a partial archive at the
        destination.

    Args:
    ---------------
        path: Destination checkpoint file.
        state: PyTorch-serializable checkpoint state.
    """
    with atomic_file(path) as file:
        torch.save(state, file)


def load_checkpoint(path: Path) -> dict:
    """
    Description:
    ---------------
        Deserialize a checkpoint on CPU using PyTorch's restricted loader.

    Args:
    ---------------
        path: Checkpoint to load.

    Returns:
    ---------------
        Saved state keyed by checkpoint field.
    """
    return torch.load(path, map_location="cpu", weights_only=True)


def random_state(device: torch.device) -> dict:
    """
    Description:
    ---------------
        Capture the PyTorch generators that control training dropout.

    Args:
    ---------------
        device: Device hosting the model.

    Returns:
    ---------------
        The CPU generator state and the CUDA generator state when applicable.
    """
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device)
        if device.type == "cuda"
        else None,
    }


def restore_random_state(state: dict, device: torch.device) -> None:
    """
    Description:
    ---------------
        Restore the generators before the next training epoch.

    Args:
    ---------------
        state: Saved CPU and optional CUDA generator states.
        device: Device hosting the resumed model.

    Raises:
    ---------------
        ValueError: The saved and current device types differ.
    """
    cuda_state = state["torch_cuda"]
    if (cuda_state is not None) != (device.type == "cuda"):
        raise ValueError("Resume on the same device type as the original run.")
    torch.set_rng_state(state["torch_cpu"])
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
