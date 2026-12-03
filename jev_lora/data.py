"""Load BEV Decision and reproduce the notebook's question splits."""

# Standard library
import json
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from random import Random
from typing import Any

# Third-party libraries
from datasets import Dataset, DatasetDict, Features, List, Value, load_dataset
from huggingface_hub import hf_hub_download

# Project modules
from .config import RunConfig

TASK_IDS = {"choice": 0, "noul": 1, "score": 2}
TASK_HINTS = {
    "choice": "Choose the best option.",
    "noul": "Answer yes or no.",
    "score": "Rate it on the given scale.",
}

DATASET_ID = "avbiswas/bev-decision"
DATASET_FILES = {"train": "data/train.parquet", "test": "data/test.parquet"}
STATE_SPLIT_SEED = 42
VALIDATION_SEED = 43
FIXED_TEST_SEED = 44
VALIDATION_FRACTION = 0.1
VALIDATION_SIZE = 5_513
FIXED_TEST_SIZE = 10_275

QUESTION_FEATURES = Features(
    {
        "state": Value("string"),
        "instructions": Value("string"),
        "task_type": Value("string"),
        "choices": List(Value("string")),
        "target_idx": Value("int64"),
        "domain": Value("string"),
        "question_id": Value("string"),
    }
)


@dataclass(frozen=True, slots=True)
class DatasetSplits:
    """
    Description:
    ---------------
        Hold prepared splits, fixed test membership, and data provenance.
    """

    train: Dataset
    validation: Dataset
    test: Dataset
    fixed_test_ids: frozenset[str]
    manifest: dict


def _resolve_files(data_dir: Path) -> dict[str, Path]:
    """
    Description:
    ---------------
        Reuse local Parquet files and download individual missing splits.

    Args:
    ---------------
        data_dir: Root of the local dataset directory.

    Returns:
    ---------------
        A path for each official split.
    """
    files = {}
    for split, filename in DATASET_FILES.items():
        local_file = data_dir / filename
        if not local_file.is_file():
            local_file = Path(
                hf_hub_download(
                    repo_id=DATASET_ID,
                    repo_type="dataset",
                    filename=filename,
                    local_dir=data_dir,
                )
            )
        files[split] = local_file
    return files


def _split_by_state(source: DatasetDict) -> DatasetDict:
    """
    Description:
    ---------------
        Assign whole training states to validation before expanding their
        questions.

    Args:
    ---------------
        source: Official training and test rows.

    Returns:
    ---------------
        Disjoint train, validation, and test datasets.

    Raises:
    ---------------
        ValueError: Official splits share a state or train has too few states.
    """
    train_states = list(source["train"]["state"])
    groups = sorted(set(train_states))
    if set(groups).intersection(source["test"]["state"]):
        raise ValueError(
            "The original train and test splits share at least one state."
        )
    if len(groups) < 2:
        raise ValueError(
            "At least two training states are required for a validation split."
        )

    # Sort before shuffling so set iteration order cannot change membership.
    Random(STATE_SPLIT_SEED).shuffle(groups)
    count = max(1, int(len(groups) * VALIDATION_FRACTION))
    validation_states = set(groups[:count])
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for index, state in enumerate(train_states):
        indices = (
            validation_indices if state in validation_states else train_indices
        )
        indices.append(index)

    return DatasetDict(
        {
            "train": source["train"].select(train_indices),
            "validation": source["train"].select(validation_indices),
            "test": source["test"],
        }
    )


def _answer_options(question: dict, question_id: str) -> tuple[list[str], int]:
    """
    Description:
    ---------------
        Normalize each task's possible answers and resolve the target index.

    Args:
    ---------------
        question: Decoded task definition and label.
        question_id: Source ID used to locate invalid rows.

    Returns:
    ---------------
        Ordered option texts and the index of the correct option.

    Raises:
    ---------------
        ValueError: The task, label, index, or an option does not meet the
            dataset contract.
    """
    task = question["type"]
    label = question["label"]
    if task == "choice":
        criteria = question["criteria"]
        keys = list(criteria)
        if label not in keys:
            raise ValueError(
                f"{question_id}: choice label is absent from the criteria."
            )
        options = [
            f"{key}: {criteria[key]}" if criteria[key] else key for key in keys
        ]
        target = keys.index(label)
    elif task == "noul":
        if type(label) is not bool:
            raise ValueError(f"{question_id}: noul label must be a boolean.")
        options = ["No", "Yes"]
        target = int(label)
    elif task == "score":
        options = [
            f"{index}: {level}"
            for index, level in enumerate(question["criteria"])
        ]
        target = label
    else:
        raise ValueError(f"{question_id}: unsupported task type.")

    if type(target) is not int or not 0 <= target < len(options):
        raise ValueError(
            f"{question_id}: target index is outside the options."
        )
    if any(not option.strip() for option in options):
        raise ValueError(f"{question_id}: an answer option is blank.")
    return options, target


def _flatten_questions(rows: dict, *, source_split: str) -> dict:
    """
    Description:
    ---------------
        Expand source rows without changing the order of questions or options.

    Args:
    ---------------
        rows: Column batches from the original dataset, including source row
            numbers.
        source_split: Original split name used in question IDs.

    Returns:
    ---------------
        Batched question columns in the normalized dataset schema.
    """
    result: dict[str, list[Any]] = {column: [] for column in QUESTION_FEATURES}
    for state, domain, payload, source_row in zip(
        rows["state"],
        rows["domain"],
        rows["questions_json"],
        rows["_source_row"],
        strict=True,
    ):
        for ordinal, question in enumerate(json.loads(payload).values()):
            # Use the source row and question order so shuffle never changes
            # the ID.
            question_id = f"{source_split}:{source_row}:{ordinal}"
            options, target = _answer_options(question, question_id)
            result["state"].append(state)
            result["instructions"].append(question["instructions"])
            result["task_type"].append(question["type"])
            result["choices"].append(options)
            result["target_idx"].append(target)
            result["domain"].append(domain)
            result["question_id"].append(question_id)
    return result


def _id_manifest(ids: list[str]) -> dict:
    """
    Description:
    ---------------
        Identify a split by its question count and ordered membership.

    Args:
    ---------------
        ids: Stable question IDs in their evaluation or training order.

    Returns:
    ---------------
        The count and SHA-256 hash of those IDs.
    """
    return {
        "count": len(ids),
        "ordered_ids_sha256": sha256("\n".join(ids).encode()).hexdigest(),
    }


def load_splits(config: RunConfig) -> DatasetSplits:
    """
    Description:
    ---------------
        Load normalized BEV Decision questions and reproduce evaluation
        membership.

    Args:
    ---------------
        config: Data path, training seed, and smoke setting.

    Returns:
    ---------------
        The three datasets, fixed test IDs, and provenance manifest.

    Raises:
    ---------------
        ValueError: A split is empty or the source data violates the split or
            label rules.
    """
    files = _resolve_files(config.data_dir)
    source = load_dataset(
        "parquet",
        data_files={split: str(file) for split, file in files.items()},
        cache_dir=str(config.data_dir / "cache"),
    )
    for split, rows in source.items():
        source[split] = rows.add_column("_source_row", list(range(len(rows))))

    questions = _split_by_state(source)
    for split, rows in questions.items():
        questions[split] = rows.map(
            _flatten_questions,
            batched=True,
            features=QUESTION_FEATURES,
            remove_columns=rows.column_names,
            fn_kwargs={"source_split": "test" if split == "test" else "train"},
        )
        if not len(questions[split]):
            raise ValueError(f"The {split} split contains no questions.")

    train = questions["train"].shuffle(seed=config.seed)
    # Evaluation seeds stay fixed when the training shuffle seed changes.
    validation = questions["validation"].shuffle(seed=VALIDATION_SEED)
    validation = validation.select(
        range(min(VALIDATION_SIZE, len(validation)))
    )
    test = questions["test"]
    fixed = test.shuffle(seed=FIXED_TEST_SEED).select(
        range(min(FIXED_TEST_SIZE, len(test)))
    )

    if config.smoke:
        train = train.select(range(min(128, len(train))))
        validation = validation.select(range(min(64, len(validation))))
        test = test.select(range(min(128, len(test))))

    # Intersect by stable ID so a smoke run counts only questions it evaluated.
    test_ids = list(test["question_id"])
    fixed_ids = frozenset(fixed["question_id"]).intersection(test_ids)
    file_hashes = {}
    for split, file in files.items():
        with file.open("rb") as stream:
            file_hashes[split] = file_digest(stream, "sha256").hexdigest()
    manifest = {
        "dataset_id": DATASET_ID,
        "parquet_sha256": file_hashes,
        "split_parameters": {
            "state_split_seed": STATE_SPLIT_SEED,
            "validation_fraction": VALIDATION_FRACTION,
            "train_shuffle_seed": config.seed,
            "validation_shuffle_seed": VALIDATION_SEED,
            "validation_size": VALIDATION_SIZE,
            "fixed_test_shuffle_seed": FIXED_TEST_SEED,
            "fixed_test_size": FIXED_TEST_SIZE,
            "smoke": config.smoke,
        },
        "splits": {
            "train": _id_manifest(list(train["question_id"])),
            "validation": _id_manifest(list(validation["question_id"])),
            "test": _id_manifest(test_ids),
            "fixed_test": _id_manifest(
                [
                    question_id
                    for question_id in test_ids
                    if question_id in fixed_ids
                ]
            ),
        },
    }
    return DatasetSplits(train, validation, test, fixed_ids, manifest)
