# Jev-like

**Decision models built on Qwen3-0.6B.** Given a question, its context, and a set of answer options, Jev-like scores the options in one model pass. The architecture is designed so that reordering options reorders their scores.

[Notebooks](#notebooks) · [Architecture](#architecture) · [Results](#results) · [Running the notebooks](#running-the-notebooks) · [Roadmap](#roadmap)

> [!IMPORTANT]
> **Project in progress.** The two notebooks document the experiments. The next milestone is a full training pipeline for Jev-LoRA, using all **225,410 questions in the current training split** of BEV Decision.

## Notebooks

Both notebooks are written in Russian and include saved outputs for the experiments.

| Notebook | What it covers |
| --- | --- |
| [Jev-RU](ipynb/Jev-RU.ipynb) | A walkthrough from tokenization and attention masks to the decision head. Trains the baseline with 20 frozen Qwen3 layers and compares both models' errors, calibration, and sensitivity to option order. |
| [Jev-RU-LoRA](ipynb/Jev-RU-LoRA.ipynb) | Trains the decision head with LoRA adapters across all 28 Qwen3 layers. Includes a 28-layer frozen control, validation-based checkpoint selection, and evaluation on the fixed and full test sets. |

## Architecture

Jev-like uses a joint encoder. A block attention mask lets each option attend to the question and its own tokens. Options start at the same position ID, and a shared decision head scores their representations relative to the answer representation. Together, these choices are designed to preserve each option's score when its position in the input changes.

```mermaid
flowchart TD
    input["Question, context, and answer options"]
    encode["Qwen3-0.6B with block attention and shared option positions"]
    states["Option representations and answer representation"]
    head["ChoiceHead with shared scoring weights"]
    output["Probability for each valid option"]
    input --> encode --> states --> head --> output
```

The same head handles three BEV Decision task types: `choice` (select an option), `noul` (answer yes or no), and `score` (choose a level on an ordered scale). The [decision head diagram](assets/jev-full-decision-head.png) shows the attention blocks and final scoring operation.

## Results

**79.32% test accuracy with LoRA, up from 56.3% on the same 10,275 questions.** The experiments used 50,000 training questions per configuration. The LoRA run trained the adapters and `ChoiceHead` together while keeping the original Qwen3 weights frozen.

| Configuration | Fixed test accuracy (10,275) | Full test accuracy (46,320) |
| --- | ---: | ---: |
| 20 frozen layers + `ChoiceHead` | 56.3% | — |
| 28 frozen layers + `ChoiceHead` | 58.19% | 58.49% |
| **28 layers + LoRA + `ChoiceHead`** | **79.32%** | **80.06%** |

The fixed test set is a subset of the full test set. The frozen and LoRA runs used different optimization settings, so the results compare the configurations as trained.

<details>
<summary><strong>Validation and calibration</strong></summary>

On 5,513 validation questions in the main notebook, LoRA improved accuracy from **57.81% to 80.59%** and lowered negative log-likelihood from **0.9257 to 0.5590**. Its mean confidence was **87.28%**, and expected calibration error rose from **3.30 to 6.69 percentage points**. The largest confidence gap for LoRA was on `choice` tasks. See the reliability diagram and per-task results in [Jev-RU](ipynb/Jev-RU.ipynb).

</details>

## Running the notebooks

Use a Jupyter environment with a CUDA-capable GPU and PyTorch, Transformers, PEFT, Datasets, Hugging Face Hub, NumPy, pandas, and Matplotlib installed. The saved LoRA experiment ran in BF16.

1. Open [Jev-RU](ipynb/Jev-RU.ipynb) and run the setup cells to download Qwen3-0.6B and save the local model and tokenizer. The default model directory is `/mnt/data/huggingface/qwen3-0.6b`.
2. Run the data preparation and training sections for the baseline, or open [Jev-RU-LoRA](ipynb/Jev-RU-LoRA.ipynb) to train the 28-layer configurations. The notebooks load BEV Decision from local Parquet files or download them from Hugging Face.
3. On a different machine, update the data, model, and output paths in the notebook. To compare both models in Part 11 of Jev-RU, keep the trained baseline head in the current kernel and point the loading cell to the checkpoint produced by the LoRA run.

## Roadmap

The next stage is to turn the notebook experiment into a repeatable training pipeline and run Jev-LoRA on the entire current training split.

- Move data preparation, training, and evaluation into configurable entry points.
- Train on the full training split and save resumable checkpoints with the adapter, decision head, and training state.
- Keep the validation and test splits fixed so the full-data run can be compared with the 50,000-question experiment. Report accuracy, calibration, and sensitivity to option order.

## License

[MIT](LICENSE)
