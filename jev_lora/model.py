"""Build the Qwen3 backbone, LoRA adapters, and shared decision head."""

# Future annotations
from __future__ import annotations

# Standard library
import math
from typing import TYPE_CHECKING

# Third-party libraries
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from transformers import Qwen3Model

# Project modules
from .data import TASK_IDS

# Imports used only for type checking
if TYPE_CHECKING:
    # Project modules
    from .batching import Batch
    from .config import RunConfig


LORA_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class SelfAttention(nn.Module):
    """
    Description:
    ---------------
        Mix decision-head rows with a single trainable attention projection.
    """

    def __init__(self, hidden_dim: int, new_dim: int) -> None:
        """
        Description:
        ---------------
            Initialize four linear projections for attention over the
            decision-head rows.

        Args:
        ---------------
            hidden_dim: Width of each input or output row.
            new_dim: Width of the query, key, and value projections.
        """
        super().__init__()
        self.scale = math.sqrt(new_dim)
        self.q = nn.Linear(hidden_dim, new_dim)
        self.k = nn.Linear(hidden_dim, new_dim)
        self.v = nn.Linear(hidden_dim, new_dim)
        self.o = nn.Linear(new_dim, hidden_dim)

    def forward(
        self, x: torch.Tensor, valid_keys: torch.Tensor
    ) -> torch.Tensor:
        """
        Description:
        ---------------
            Mix rows using scaled dot-product attention over valid keys.

        Args:
        ---------------
            x: Input with shape (batch, rows, hidden_dim).
            valid_keys: Boolean validity for each key row.

        Returns:
        ---------------
            Attention output with the same shape as the input.
        """
        queries = self.q(x)
        keys = self.k(x)
        values = self.v(x)
        scores = queries @ keys.transpose(-2, -1) / self.scale
        scores = scores.masked_fill(~valid_keys[:, None, :], float("-inf"))
        return self.o(scores.softmax(dim=-1) @ values)


class AttentionBlock(nn.Module):
    """
    Description:
    ---------------
        Apply pre-normalized attention and a feed-forward residual update.
    """

    def __init__(self, hidden_dim: int, new_dim: int) -> None:
        """
        Description:
        ---------------
            Construct the pre-normalized attention and feed-forward branches.

        Args:
        ---------------
            hidden_dim: Width of each decision-head row.
            new_dim: Inner width of the branches.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = SelfAttention(hidden_dim, new_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, new_dim),
            nn.GELU(),
            nn.Linear(new_dim, hidden_dim),
        )

    def forward(
        self, x: torch.Tensor, valid_keys: torch.Tensor
    ) -> torch.Tensor:
        """
        Description:
        ---------------
            Apply the attention and feed-forward residual updates.

        Args:
        ---------------
            x: Decision-head rows.
            valid_keys: Mask of rows that attention may read.

        Returns:
        ---------------
            Updated rows in the original order.
        """
        attended = x + self.attn(self.norm1(x), valid_keys)
        return attended + self.mlp(self.norm2(attended))


class ChoiceHead(nn.Module):
    """
    Description:
    ---------------
        Score each valid option against the answer representation.
    """

    def __init__(
        self,
        hidden_dim: int,
        new_dim: int,
        num_layers: int,
        num_task_types: int,
    ) -> None:
        """
        Description:
        ---------------
            Initialize the task embedding, residual blocks, and final scoring
            projections.

        Args:
        ---------------
            hidden_dim: Width of Qwen3 representations.
            new_dim: Width of the inner and score projections.
            num_layers: Number of residual attention blocks.
            num_task_types: Number of task embeddings.
        """
        super().__init__()
        self.scale = math.sqrt(new_dim)
        self.task_embedding = nn.Embedding(num_task_types, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList(
            AttentionBlock(hidden_dim, new_dim) for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.answer_proj = nn.Linear(hidden_dim, new_dim)
        self.choice_proj = nn.Linear(hidden_dim, new_dim)

    def forward(
        self,
        choice_embeddings: torch.Tensor,
        answer_embedding: torch.Tensor,
        choice_mask: torch.Tensor,
        task_type: torch.Tensor,
    ) -> torch.Tensor:
        """
        Description:
        ---------------
            Compare contextualized option rows with the answer row in a shared
            score space.

        Args:
        ---------------
            choice_embeddings: Option vectors, including padded entries.
            answer_embedding: Answer vector for each question.
            choice_mask: Boolean flags for real options.
            task_type: Task embedding index for each question.

        Returns:
        ---------------
            One logit per option. Padding receives negative infinity.
        """
        task = self.task_embedding(task_type).unsqueeze(1)
        x = self.input_norm(
            torch.cat(
                [task, choice_embeddings, answer_embedding.unsqueeze(1)], dim=1
            )
        )
        # Task and answer rows remain visible even when option rows are padded.
        always_valid = torch.ones_like(task_type, dtype=torch.bool).unsqueeze(
            1
        )
        valid_keys = torch.cat(
            [always_valid, choice_mask, always_valid], dim=1
        )
        for layer in self.layers:
            x = layer(x, valid_keys)
        x = self.final_norm(x)
        answer = self.answer_proj(x[:, -1])
        choices = self.choice_proj(x[:, 1:-1])
        logits = (choices @ answer.unsqueeze(-1)).squeeze(-1) / self.scale
        return logits.masked_fill(~choice_mask, float("-inf"))


class JevLoRA(nn.Module):
    """
    Description:
    ---------------
        Extract option and answer representations and score them in FP32.
    """

    def __init__(self, backbone: PeftModel, head: ChoiceHead) -> None:
        """
        Description:
        ---------------
            Keep the adapted backbone and the head together for training and
            evaluation.

        Args:
        ---------------
            backbone: Qwen3 model with PEFT adapters.
            head: Decision head for the backbone width.
        """
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, batch: Batch) -> torch.Tensor:
        """
        Description:
        ---------------
            Read option and answer vectors from Qwen3 and pass them to the
            decision head.

        Args:
        ---------------
            batch: Model inputs, masks, and read indices on the model device.

        Returns:
        ---------------
            FP32 option logits with invalid options masked.
        """
        hidden = self.backbone(
            input_ids=batch.input_ids,
            position_ids=batch.position_ids,
            attention_mask=batch.attention_mask,
            use_cache=False,
        ).last_hidden_state
        # Use each question's read indices within its own padded sequence.
        rows = torch.arange(hidden.size(0), device=hidden.device)
        choices = hidden[rows[:, None], batch.choice_indices]
        choices = choices.masked_fill(~batch.choice_mask.unsqueeze(-1), 0)
        answers = hidden[rows, batch.answer_indices]
        return self.head(
            choices.float(),
            answers.float(),
            batch.choice_mask,
            batch.task_types,
        )


def build_model(config: RunConfig, device: torch.device) -> JevLoRA:
    """
    Description:
    ---------------
        Load Qwen3 and attach seven LoRA projections per decoder layer.

    Args:
    ---------------
        config: Local model path, precision, seed, and checkpointing setting.
        device: Model device.

    Returns:
    ---------------
        The adapted backbone and its decision head.

    Raises:
    ---------------
        ValueError: The backbone has a different layer count.
        RuntimeError: The trainable parameters do not match the adapter
            configuration.
    """
    torch.manual_seed(config.seed)
    dtype = torch.bfloat16 if config.dtype == "bf16" else torch.float32
    backbone = Qwen3Model.from_pretrained(
        config.model_path,
        dtype=dtype,
        local_files_only=True,
        attn_implementation="sdpa",
    ).to(device)  # type: ignore[arg-type]
    layer_count = backbone.config.num_hidden_layers
    if layer_count != 28:
        raise ValueError(
            f"Expected a 28-layer Qwen3 backbone, found {layer_count}."
        )

    backbone.config.use_cache = False
    # Freeze the base weights before installing trainable adapters.
    backbone.requires_grad_(False)
    # Keep the notebook's rank and scaling so the adapter weights fit.
    adapted = get_peft_model(
        backbone,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=LORA_MODULES,
        ),
    )
    if config.gradient_checkpointing:
        adapted.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    trainable = [
        name
        for name, weight in adapted.named_parameters()
        if weight.requires_grad
    ]
    expected = layer_count * len(LORA_MODULES) * 2
    if len(trainable) != expected or any(
        "lora_" not in name for name in trainable
    ):
        raise RuntimeError(
            f"Expected {expected} trainable LoRA matrices in the backbone."
        )

    # Seed the head independently of adapter initialization.
    torch.manual_seed(config.seed + 1)
    head = ChoiceHead(
        hidden_dim=backbone.config.hidden_size,
        new_dim=512,
        num_layers=2,
        num_task_types=len(TASK_IDS),
    ).to(device=device, dtype=torch.float32)
    return JevLoRA(adapted, head)
