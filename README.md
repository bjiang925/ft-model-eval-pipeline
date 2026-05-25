# Fine-tuned Models Evaluation Pipeline

A permanent, reusable evaluation pipeline for fine-tuned language models. Designed to be called from any project directory, with results always saved alongside your project files.

Built around two evaluation tracks — **numeric** (for financial and math reasoning tasks) and **text** (semantic/lexical similarity) — so you can pick the right measurement for the task.

---

## Folder Structure

```
~/ft-model-eval-pipeline/
├── config.yaml               ← Controls paths, model, tolerances, and key names.
├── evaluate.py               ← Single entry point. Always call this.
├── requirements.txt
├── metrics/
│   ├── **init**.py
│   ├── numeric_metrics.py    ← Execution Accuracy, Exact Match
│   └── text_metrics.py       ← BERTScore, ROUGE-L, Token F1
└── utils/
├── **init**.py
├── io.py                 ← Loads predictions and references from JSON or CSV
└── report.py             ← Prints to terminal and saves timestamped JSON reports
```

---

## Installation

```bash
git clone [https://github.com/bjiang925/ft-model-eval-pipeline.git](https://github.com/bjiang925/ft-model-eval-pipeline.git)
cd ft-model-eval-pipeline
pip install -r requirements.txt
```

On first run, the configured BERTScore backbone (defaults to `microsoft/deberta-v2-xlarge-mnli`, ~1.8GB) will be downloaded automatically to the cache directory defined in `config.yaml`. Every subsequent run reuses the cached version.

---

## Configuration

All settings live in `config.yaml`. Configure this to match your local setup.

```yaml
hf_cache_dir: "./cache/huggingface"                      # Where model weights are stored
bertscore_model: "microsoft/deberta-v2-xlarge-mnli"       # BERTScore backbone
numeric_tolerance: 1.0e-4                                 # Max allowed difference for numeric match
pred_key: "prediction"                                    # Key name in your predictions JSON/CSV
gold_key: "answer"                                        # Key name in your references JSON/CSV
```

* **`pred_key` / `gold_key`**: Different datasets and model outputs use different key names (`"output"`, `"gold"`, `"answer"`, etc.). Update these two fields when switching datasets — no code changes needed.
* **`hf_cache_dir`**: Points to your preferred cache directory or separate storage drive to avoid filling your home directory with model weights.

---

## Input File Formats

The pipeline takes two separate files:

| Argument | What it contains |
| --- | --- |
| `--predictions` | Your model's output on the test set |
| `--references` | The ground truth answers from the test dataset |

Both files must have the same number of entries in the same order.

**JSON format (predictions):**

```json
[
  {"prediction": "0.32"},
  {"prediction": "14.5%"},
  ...
]
```

**JSON format (references):**

```json
[
  {"answer": "0.32"},
  {"answer": "14.8%"},
  ...
]
```

CSV format is also supported. The column headers must match the `pred_key` and `gold_key` defined in `config.yaml`.

---

## Usage

Always `cd` into your project directory first. The `results/` folder will be created locally within that directory.

```bash
cd /path/to/your/project

python /path/to/ft-model-eval-pipeline/evaluate.py \
  --predictions ./outputs/model_predictions.json \
  --references  ./data/test.json \
  --mode        both \
  --model-path  /path/to/your/models/your-model-name
```

### Arguments

| Argument | Required | Description |
| --- | --- | --- |
| `--predictions` | Yes | Path to model output file (.json or .csv) |
| `--references` | Yes | Path to ground truth file (.json or .csv) |
| `--mode` | Yes | `numeric`, `text`, or `both` |
| `--model-path` | No | Path to model folder. The folder name is used as the model label in reports. |
| `--config` | No | Path to config.yaml. Defaults to the one inside `ft-model-eval-pipeline/`. |

### Mode Selection Guide

| Task type | Recommended mode |
| --- | --- |
| Math reasoning, financial QA, any numerical answer | `numeric` |
| Summarization, open-ended generation, explanations | `text` |
| Models that output both reasoning chain and a final number | `both` |

---

## Metrics

### Numeric Track

* **Execution Accuracy**: Extracts the numerical value from both the prediction and reference, then checks whether they are within the configured tolerance (`numeric_tolerance` in config). Falls back to string exact match if no number can be parsed from either side.
* **Exact Match**: After stripping punctuation, currency symbols, and percentage signs, checks whether the two strings are identical. Useful as a secondary signal alongside execution accuracy.

### Text Track

* **BERTScore**: Uses contextual embeddings from the configured backbone to measure semantic similarity between prediction and reference. Reports Precision, Recall, and F1. Best used when the answer is a sentence or phrase rather than a single number.
* **ROUGE-L**: Measures the longest common subsequence between prediction and reference at the token level. Standard metric for generation tasks.
* **Token F1**: Computes token overlap (precision/recall balance) between the bag-of-words of prediction and reference.

---

## Output

Each run produces a timestamped JSON file in a local `results/` folder inside your current project directory.

```
/your/project/
└── results/
    ├── <model-name>_numeric_<timestamp>.json
    └── <model-name>_text_<timestamp>.json

```

Report file format:

```json
{
  "model": "your-model-name",
  "mode": "numeric",
  "timestamp": "20260522_143201",
  "results": {
    "exact_match": 0.612,
    "execution_accuracy": 0.671,
    "n_samples": 1147
  }
}
```

---

## Benchmarking New Models

No pipeline changes needed. Just point to the new model's output file and folder path:

```bash
cd /path/to/your/project

python /path/to/ft-model-eval-pipeline/evaluate.py \
  --predictions ./outputs/new_model_predictions.json \
  --references  ./data/test.json \
  --mode        numeric \
  --model-path  /path/to/your/models/new-model-architecture
```

If the new model's output file uses different key names, remember to update `pred_key` in `config.yaml` before running the evaluation.
