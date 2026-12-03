<div align="center">

# Jev-like

**Decision models built on Qwen3-0.6B**

Score answer options in a single forward pass using block attention and a shared decision head.

`Python 3.12` · `PyTorch 2.11 + CUDA 12.8` · `BEV Decision` · `MIT`

</div>

---

| Get started                                         | Explore the project                     | Inspect the experiment                    |
| :-------------------------------------------------- | :-------------------------------------- | :---------------------------------------- |
| [Quick start](#quick-start)                         | [Architecture](#architecture)           | [Benchmarks](#benchmarks)                 |
| [Training and evaluation](#training-and-evaluation) | [Notebooks](#notebooks)                 | [Experimental setup](#experimental-setup) |
| [Configuration](#configuration)                     | [Project structure](#project-structure) | [Limitations](#limitations)               |

## At a glance

The full-data Jev-LoRA run reached **85.36% accuracy on the fixed 10,275-question test set** and **85.56% on all 46,320 test questions**. Expanding training from 50,000 to **225,410 questions** improved accuracy by **6.04 percentage points** on the fixed test set.

The CLI supports training, resuming from the last completed epoch, and evaluating the checkpoint selected on validation. Two notebooks document the frozen-backbone baseline and the smaller LoRA experiment.

## Quick start

Run the commands below from the repository root. The locked environment targets Linux x86-64, Python 3.12, and an NVIDIA GPU. It uses PyTorch 2.11 with CUDA 12.8.

### Install the environment

```bash
uv sync --locked --python 3.12
uv run --locked python -c "import torch; print(torch.cuda.is_available())"
```

### Prepare the model and data

The CLI loads a local copy of Qwen3-0.6B. If the weights and tokenizer are already available, pass their directory with `--model-path`. To download the model to a new local directory, run:

```bash
uv run --locked hf download Qwen/Qwen3-0.6B --local-dir ./local-models/Qwen3-0.6B
```

Under `--data-dir`, the pipeline looks for `data/train.parquet` and `data/test.parquet`. It downloads missing files from the BEV Decision dataset. The default paths match the experiment environment. [BEV Decision dataset](https://huggingface.co/datasets/avbiswas/bev-decision)

### Run a smoke check

```bash
uv run --locked python -m jev_lora train \
  --run-dir ./runs/jev-lora-smoke \
  --model-path ./local-models/Qwen3-0.6B \
  --data-dir ./bev-decision \
  --smoke
```

The smoke run exercises training, checkpointing, validation, and testing on small subsets. Use a fresh run directory for each new run.

## Training and evaluation

Omit `--smoke` to train on the full split. The default run lasts three epochs.

```bash
uv run --locked python -m jev_lora train \
  --run-dir ./runs/jev-lora-full \
  --model-path ./local-models/Qwen3-0.6B \
  --data-dir ./bev-decision
```

Resume an interrupted run or repeat evaluation from the same directory. The CLI reads the saved configuration and verifies the model and dataset fingerprints.

```bash
uv run --locked python -m jev_lora resume --run-dir ./runs/jev-lora-full
uv run --locked python -m jev_lora evaluate --run-dir ./runs/jev-lora-full
```

| File           | Contents                                                         |
| :------------- | :--------------------------------------------------------------- |
| `run.json`     | Resolved configuration, software versions, and model file hashes |
| `splits.json`  | Parquet hashes, split settings, counts, and ordered ID digests   |
| `best.pt`      | LoRA adapters and `ChoiceHead` from the best validation epoch    |
| `last.pt`      | Latest state for resuming, including optimizer and scheduler     |
| `history.json` | Training and validation metrics for each completed epoch         |
| `results.json` | Test and validation metrics, calibration, and option-order check |

## Architecture

Jev-like uses Qwen3-0.6B as a joint encoder. A block attention mask lets each option see the question and its own preceding tokens. Each option begins at the same position ID. `ChoiceHead` scores the option representations against the answer representation and applies a mask to the padded options before normalization.

```mermaid
flowchart TD
    input["Question, context, and answer options"]
    encode["Qwen3-0.6B with block attention and shared option positions"]
    states["Option and answer representations"]
    head["Shared ChoiceHead"]
    output["Probability for each valid option"]
    input --> encode --> states --> head --> output
```

The same head handles `choice` (select an option), `noul` (yes or no), and `score` (select a level on an ordered scale). The full-data run froze the base weights and trained LoRA adapters in the attention and MLP projections of all 28 layers alongside the head. [Detailed decision-head diagram](assets/jev-full-decision-head.png)

## Experimental setup

The full run used BF16 on a single NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPU. Validation holds out whole states from the original training data before expanding them into questions. The fixed test set is drawn from the official test set, and both benchmark sizes are evaluated in one pass.

| Split         | Questions | Role                                         |
| :------------ | --------: | :------------------------------------------- |
| Train         | 225,410   | Update the adapters and decision head        |
| Validation    | 5,513     | Select the best epoch                        |
| Fixed test    | 10,275    | Compare with the earlier notebook runs       |
| Official test | 46,320    | Evaluate the selected model on the full test |

### Configuration

<details>
<summary><strong>Full-run defaults</strong></summary>

| Setting              | Value                                                      |
| :------------------- | :--------------------------------------------------------- |
| Model                | Qwen3-0.6B, all 28 layers                                  |
| LoRA                 | Rank 16, alpha 32, dropout 0.05                            |
| Decision head        | 2 attention blocks, projection width 512                   |
| Precision            | BF16 backbone, FP32 head                                   |
| Epochs and seed      | 3 epochs, seed 42                                          |
| Batch size           | 64 questions per optimizer step, at most 32 per microbatch |
| Optimizer            | AdamW                                                      |
| Learning rates       | LoRA `1e-4`, head `2e-4`                                   |
| Schedule             | 5% warmup, then cosine decay                               |
| Checkpoint selection | Highest validation accuracy, then lowest validation loss   |

</details>

Run `uv run --locked python -m jev_lora train --help` to see the available overrides. The defaults and model construction are in [config.py](jev_lora/config.py) and [model.py](jev_lora/model.py).

## Benchmarks

| Configuration                       | Train questions | Fixed test accuracy | Full test accuracy |
| :---------------------------------- | --------------: | ------------------: | -----------------: |
| 20 frozen layers + `ChoiceHead`     | 50,000          | 56.3%               | —                  |
| 28 frozen layers + `ChoiceHead`     | 50,000          | 58.19%              | 58.49%             |
| 28 layers + LoRA + `ChoiceHead`     | 50,000          | 79.32%              | 80.06%             |
| **28 layers + LoRA + `ChoiceHead`** | **225,410**     | **85.36%**          | **85.56%**         |

### Full-test breakdown

| Task        | Questions  | Accuracy   | Loss       | ECE       |
| :---------- | ---------: | ---------: | ---------: | --------: |
| `choice`    | 18,808     | 88.36%     | 0.4178     | 5.83%     |
| `noul`      | 17,572     | 90.54%     | 0.3326     | 4.95%     |
| `score`     | 9,940      | 71.44%     | 0.7971     | 8.45%     |
| **Overall** | **46,320** | **85.56%** | **0.4669** | **6.06%** |

Loss is mean cross-entropy. ECE is the expected calibration error, calculated from ten confidence intervals. The model's mean confidence on the full test was **91.61%**, about **6.06 percentage points** above its measured accuracy.

<details>
<summary><strong>Validation by epoch</strong></summary>

| Epoch | Accuracy | Loss   |
| ----: | -------: | -----: |
| 1     | 83.89%   | 0.4177 |
| 2     | 86.31%   | 0.3566 |
| 3     | 86.41%   | 0.4417 |

Epoch 3 was selected for its higher validation accuracy. Epoch 2 had lower cross-entropy.

</details>

### Limitations

- **Calibration remains uneven.** Ordered-scale questions had the lowest test accuracy and the highest ECE of the three tasks.
- **Option ordering.** Reversing the options left all 24 sampled validation predictions unchanged. The largest probability shift was **2.46 percentage points**, above the **2.00-point** tolerance, so the probability check failed.
- **Comparability.** The frozen and LoRA configurations used different optimization settings. The fixed test set is part of the full test set, so the two scores describe overlapping questions.

## Notebooks

Both notebooks are written in Russian and include saved experiment outputs.

| Notebook                               | What it covers                                                    |
| :------------------------------------- | :---------------------------------------------------------------- |
| [Jev-RU](ipynb/Jev-RU.ipynb)           | Tokenization, masks, the frozen baseline, errors, and calibration |
| [Jev-RU-LoRA](ipynb/Jev-RU-LoRA.ipynb) | LoRA and the 28-layer frozen control on 50,000 training questions |

To use the project environment in a Jupyter server on the same host, register it and select **Python (Jev-like)**:

```bash
uv run --locked python -m ipykernel install --user --name jev-like --display-name "Python (Jev-like)"
```

Run the setup and training cells in order. Update the notebook paths for your machine. Part 11 of Jev-RU uses the trained baseline head in the current kernel and loads a separate LoRA checkpoint.

## Project structure

```text
Jev-like/
├── assets/           # Architecture and tutorial illustrations
├── ipynb/            # Baseline and LoRA experiment notebooks
├── jev_lora/
│   ├── __main__.py   # Train, resume, and evaluate commands
│   ├── config.py     # Run settings
│   ├── data.py       # BEV Decision loading and split construction
│   ├── batching.py   # Tokenization, positions, and attention masks
│   ├── model.py      # Qwen3, LoRA, and ChoiceHead
│   ├── train.py      # Gradient accumulation and epoch selection
│   ├── evaluation.py # Metrics and option-order checks
│   └── checkpoint.py # Atomic saves and state restoration
├── tests/            # Data, batching, and checkpoint tests
├── pyproject.toml    # Environment requirements
└── uv.lock           # Locked dependencies
```

Run the tests with:

```bash
uv run --locked python -m unittest discover -s tests
```

## License

[MIT](LICENSE)

---

<div align="center">

### ⭐ If you like this project, give it a star on GitHub.

**Made in Russia with love ❤️**

*Last updated: December 2026*

</div>
