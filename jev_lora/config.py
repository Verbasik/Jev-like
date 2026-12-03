"""Define settings for reproducible Jev-LoRA training runs."""

# Standard library
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RunConfig:
    """
    Description:
    ---------------
        Hold immutable settings shared by training, evaluation, and resumption.
    """

    data_dir: Path = Path("/mnt/data/data")
    model_path: Path = Path("/mnt/data/huggingface/qwen3-0.6b")
    seed: int = 42
    epochs: int = 3
    effective_batch_size: int = 64
    microbatch_size: int = 32
    attention_budget: int = 4_194_304
    head_lr: float = 2e-4
    lora_lr: float = 1e-4
    dtype: str = "bf16"
    gradient_checkpointing: bool = False
    smoke: bool = False

    def __post_init__(self) -> None:
        """
        Description:
        ---------------
            Reject settings that would prevent a valid training schedule or
            microbatch.

        Raises:
        ---------------
            ValueError: A seed, batch size, epoch count, dtype, mask budget, or
                rate is invalid.
        """
        if self.seed < 0:
            raise ValueError("The seed must be nonnegative.")
        for name in (
            "epochs",
            "effective_batch_size",
            "microbatch_size",
            "attention_budget",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive.")
        # A microbatch must fit within one optimizer update.
        if self.microbatch_size > self.effective_batch_size:
            raise ValueError(
                "Microbatch size must not exceed the effective batch size."
            )
        if self.dtype not in ("bf16", "fp32"):
            raise ValueError("Choose bf16 or fp32.")
        if not (0 < self.head_lr < 1 and 0 < self.lora_lr < 1):
            raise ValueError("Learning rates must lie between zero and one.")

    def to_json(self) -> dict:
        """
        Description:
        ---------------
            Convert settings to JSON data with absolute paths so resume is
            independent of the working directory.

        Returns:
        ---------------
            The settings with the data and model paths serialized as strings.
        """
        return {
            **asdict(self),
            "data_dir": str(self.data_dir.resolve()),
            "model_path": str(self.model_path.resolve()),
        }

    @classmethod
    def from_json(cls, settings: dict) -> "RunConfig":
        """
        Description:
        ---------------
            Rebuild settings using paths recorded when the run was created.

        Args:
        ---------------
            settings: Configuration mapping read from the run manifest.

        Returns:
        ---------------
            A validated configuration with Path values for the input
            directories.

        Examples:
        ---------------
            >>> RunConfig.from_json(RunConfig().to_json()).epochs
            3
        """
        return cls(
            **{
                **settings,
                "data_dir": Path(settings["data_dir"]),
                "model_path": Path(settings["model_path"]),
            }
        )
