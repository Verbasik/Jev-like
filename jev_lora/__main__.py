"Run full-data Jev-LoRA training, resume it, or evaluate its best checkpoint."

# Standard library
import argparse
import hashlib
import json
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

# Third-party libraries
import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

# Project modules
from .batching import TokenizedQuestion, prepare_questions
from .checkpoint import load_checkpoint, restore_weights, run_lock, write_json
from .config import RunConfig
from .data import DatasetSplits, load_splits
from .evaluation import check_permutations, evaluate
from .model import JevLoRA, build_model
from .train import train


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """
    Description:
    ---------------
        Parse the command and its options without starting a run.

    Args:
    ---------------
        argv: Arguments without the program name. None reads the process
            arguments.

    Returns:
    ---------------
        Parsed command and options.

    Raises:
    ---------------
        SystemExit: The command is invalid or help was requested.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("train", "Create a run and train on the full training split."),
        ("resume", "Continue a run from its last saved epoch."),
        ("evaluate", "Evaluate the best checkpoint from an existing run."),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument(
            "--device",
            default="cuda:0",
            help="PyTorch device, such as cuda:0 or cpu.",
        )

    training = commands.choices["train"]
    defaults = RunConfig()
    training.add_argument("--data-dir", type=Path, default=defaults.data_dir)
    training.add_argument(
        "--model-path", type=Path, default=defaults.model_path
    )
    training.add_argument(
        "--seed",
        type=int,
        default=defaults.seed,
        help="Seed for model and training order.",
    )
    training.add_argument(
        "--epochs",
        type=int,
        help="Default: 3 for a full run, 1 for a smoke run.",
    )
    training.add_argument(
        "--effective-batch-size",
        type=int,
        default=defaults.effective_batch_size,
    )
    training.add_argument(
        "--microbatch-size", type=int, default=defaults.microbatch_size
    )
    training.add_argument(
        "--attention-budget", type=int, default=defaults.attention_budget
    )
    training.add_argument("--head-lr", type=float, default=defaults.head_lr)
    training.add_argument("--lora-lr", type=float, default=defaults.lora_lr)
    training.add_argument(
        "--dtype", choices=("bf16", "fp32"), default=defaults.dtype
    )
    training.add_argument("--gradient-checkpointing", action="store_true")
    training.add_argument(
        "--smoke",
        action="store_true",
        help="Use small slices to exercise every stage.",
    )
    return parser.parse_args(argv)


def fingerprint_model(model_path: Path) -> dict[str, str]:
    """
    Description:
    ---------------
        Hash the local model and tokenizer files so a resumed run can identify
        its inputs.

    Args:
    ---------------
        model_path: Directory containing the model and tokenizer files.

    Returns:
    ---------------
        SHA-256 hashes keyed by file name.

    Raises:
    ---------------
        ValueError: The directory has no model weights.
    """
    files = sorted(
        path
        for path in model_path.iterdir()
        if path.is_file() and not path.name.startswith(".")
    )
    if not any(path.suffix in (".safetensors", ".bin") for path in files):
        raise ValueError(f"No model weights found in {model_path}.")
    hashes = {}
    for path in files:
        with path.open("rb") as file:
            hashes[path.name] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


def finish_evaluation(
    model: JevLoRA,
    splits: DatasetSplits,
    val_records: list[TokenizedQuestion] | None,
    tokenizer: PreTrainedTokenizerBase,
    config: RunConfig,
    run_dir: Path,
    *,
    pad_id: int,
    device: torch.device,
) -> None:
    """
    Description:
    ---------------
        Restore the selected epoch and write validation, permutation, and test
        results.

    Args:
    ---------------
        model: Model whose weights will be restored.
        splits: Prepared dataset splits and fixed test IDs.
        val_records: Prepared validation records, or None to tokenize them
            here.
        tokenizer: Tokenizer used for all evaluation splits.
        config: Settings saved with the run.
        run_dir: Directory containing the checkpoint and receiving the report.
        pad_id: Token ID used for padding.
        device: Device used for inference.

    Raises:
    ---------------
        ValueError: The checkpoint contains no completed epoch.
    """
    # The latest resumable checkpoint contains the authoritative best weights.
    state = load_checkpoint(run_dir / "last.pt")
    best = state["best"]
    del state
    if best is None:
        raise ValueError("This run has no completed epoch to evaluate.")
    restore_weights(model, best)
    epoch = best["epoch"]
    validation = best["validation"]
    del best

    # Evaluation-only runs tokenize validation after restoring the selected
    # weights.
    if val_records is None:
        val_records = prepare_questions(splits.validation, tokenizer)
    val_metrics = evaluate(
        model, val_records, config, pad_id=pad_id, device=device
    )
    permutation = check_permutations(
        model,
        splits.validation,
        tokenizer,
        config,
        pad_id=pad_id,
        device=device,
    )
    print(
        f"Evaluating best epoch {epoch} on "
        f"{len(splits.test):,} test questions.",
        flush=True,
    )
    test_records = prepare_questions(splits.test, tokenizer)
    test_metrics = evaluate(
        model,
        test_records,
        config,
        pad_id=pad_id,
        device=device,
        fixed_test_ids=splits.fixed_test_ids,
    )
    write_json(
        run_dir / "results.json",
        {
            "smoke": config.smoke,
            "best_epoch": epoch,
            "selection_validation": validation,
            "validation": val_metrics,
            "test": test_metrics,
            "permutations": permutation,
        },
    )
    for name in ("overall", "fixed/overall"):
        result = test_metrics[name]
        print(
            f"Test {name} | {result['count']:,} questions | "
            f"accuracy={result['accuracy']:.2%}, "
            f"loss={result['loss']:.4f}, ECE={result['ece']:.2%}",
            flush=True,
        )


def execute(args: argparse.Namespace) -> None:
    """
    Description:
    ---------------
        Run the requested command with the model, splits, and checkpoint state
        it requires.

    Args:
    ---------------
        args: Parsed command and options.

    Raises:
    ---------------
        ValueError: The device, model files, or split membership do not match
            the command requirements.
    """
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose a CPU or CUDA device.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA is unavailable. Check GPU access and the "
            "PyTorch CUDA installation."
        )

    run_dir = args.run_dir.resolve()
    run_path = run_dir / "run.json"
    if args.command == "train":
        # Persist model and data settings separately from CLI dispatch options.
        settings = vars(args).copy()
        for key in ("command", "run_dir", "device"):
            del settings[key]
        if settings["epochs"] is None:
            settings["epochs"] = 1 if args.smoke else RunConfig().epochs
        config = RunConfig(**settings)
    else:
        saved = json.loads(run_path.read_text())
        config = RunConfig.from_json(saved["config"])
        if args.command == "resume" and saved["device_type"] != device.type:
            raise ValueError(
                "Resume on the same device type as the original run."
            )

    if config.dtype == "bf16" and device.type == "cuda":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError(
                    "This GPU does not support BF16. "
                    "Start the run with --dtype fp32."
                )

    # Limit the CPU threads used to assemble dense masks.
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model_hashes = fingerprint_model(config.model_path)
    splits = load_splits(config)
    if args.command == "train":
        run_dir.mkdir(parents=True, exist_ok=False)
    with run_lock(run_dir):
        if args.command == "train":
            write_json(
                run_path,
                {
                    "config": config.to_json(),
                    "device_type": device.type,
                    "versions": {
                        name: version(name)
                        for name in (
                            "torch",
                            "transformers",
                            "peft",
                            "datasets",
                        )
                    },
                    "model_sha256": model_hashes,
                },
            )
            write_json(run_dir / "splits.json", splits.manifest)
        else:
            # Detect input changes before restoring state or overwriting
            # results.
            if model_hashes != saved["model_sha256"]:
                raise ValueError(
                    "The model or tokenizer files differ "
                    "from the original run."
                )
            if splits.manifest != json.loads(
                (run_dir / "splits.json").read_text()
            ):
                raise ValueError(
                    "The dataset or split membership differs "
                    "from the original run."
                )
            if (
                not (run_dir / "last.pt").is_file()
                and args.command == "evaluate"
            ):
                raise ValueError("This run has no saved checkpoint.")

        print(
            f"{'Smoke run' if config.smoke else 'Full run'} | "
            f"train={len(splits.train):,}, "
            f"validation={len(splits.validation):,}, "
            f"test={len(splits.test):,}, "
            f"fixed test={len(splits.fixed_test_ids):,}",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_path, local_files_only=True
        )
        pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        if pad_id is None:
            raise ValueError(
                "The tokenizer must define a padding or EOS token."
            )
        model = build_model(config, device)

        val_records = None
        if args.command != "evaluate":
            train_records = prepare_questions(splits.train, tokenizer)
            val_records = prepare_questions(splits.validation, tokenizer)
            train(
                model,
                train_records,
                val_records,
                config,
                run_dir,
                pad_id=pad_id,
                device=device,
                resume=(run_dir / "last.pt").is_file(),
            )
            del train_records
        finish_evaluation(
            model,
            splits,
            val_records,
            tokenizer,
            config,
            run_dir,
            pad_id=pad_id,
            device=device,
        )


def main(argv: Sequence[str] | None = None) -> None:
    """
    Description:
    ---------------
        Dispatch the command and report input errors or interrupted runs to the
        shell.

    Args:
    ---------------
        argv: Arguments without the program name, or None to use process
            arguments.

    Raises:
    ---------------
        SystemExit: Argument parsing fails, the command fails, or the run is
            interrupted.
    """
    args = parse_args(argv)
    try:
        execute(args)
    except KeyboardInterrupt:
        raise SystemExit(
            "Interrupted. Use resume to continue from the last saved epoch."
        ) from None
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Jev-LoRA: {exc}") from exc


if __name__ == "__main__":
    main()
