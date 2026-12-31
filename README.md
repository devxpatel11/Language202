# indic-label-breakeven

Code and results for *How many labels is a zero-shot LLM worth? Break-even points for text classification in ten Indian languages* (Dev Patel).

[![tests](https://github.com/devxpatel11/Language202/actions/workflows/tests.yml/badge.svg)](https://github.com/devxpatel11/Language202/actions/workflows/tests.yml)

The study asks how many labelled examples a small model needs before it matches a zero-shot large language model, for 16 classification problems in 11 languages. It runs on two CPU cores with 8 GB of memory. No GPU is needed, and no paid API for anything in the main results.

## What is here

| Path | Content |
|---|---|
| `src/config.py` | Cells, label glosses, budgets, seed |
| `src/prepare_data.py` | Audit of the source corpora and clean splits |
| `src/run_classical.py` | TF-IDF with logistic regression and complement naive Bayes |
| `src/embed.py`, `src/run_probe.py` | Frozen e5-small embeddings and logistic regression |
| `src/run_finetune.py` | IndicBERT v2 and MuRIL fine-tuning on CPU |
| `src/run_llm.py` | Zero-shot and few-shot LLMs through llama.cpp |
| `src/run_api.py`, `RUN_LLM_LABELS.bat` | The same zero-shot prompt on a hosted model (Gemini, Claude, OpenAI-style services) or on Ollama |
| `src/run_leak.py`, `src/run_tokens.py` | Duplicate experiment, token counts |
| `src/stats.py` | Weighted macro-F1, isotonic curves, break-even search, Holm correction |
| `src/analyze.py`, `src/resources.py`, `src/theory.py`, `src/errors.py`, `src/cost.py`, `src/figures.py` | Every table and figure in the paper |
| `results/raw/` | Saved predictions for every run, so all statistics can be recomputed without retraining |
| `results/tables/` | Tables behind the paper |
| `docs/PROTOCOL.md` | Dated analysis protocol |
| `docs/REPRODUCE.md` | Which command makes which table and figure |
| `src/label_noise.py`, `src/label_review.py`, `src/run_setfit.py` | Checks: wrong gold labels, a blind review of disputed labels by an AI system (not human labels), and SetFit |
| `human/` | Offline page for human labels on the first 100 items of a task, and its analysis |
| `tests/` | Unit tests, including a check that no test text occurs in its training pool |

## Recompute the statistics (minutes)

```bash
pip install -r requirements.txt
bash scripts/get_data.sh ext          # clones the public corpora
python src/prepare_data.py ext        # rebuilds the splits; prints the audit table
pytest -q
bash scripts/tables.sh                # tables and figures from the saved predictions
```

## Rerun everything (about 30 hours on two cores)

1. Install PyTorch (CPU build is enough), `transformers`, and build [llama.cpp](https://github.com/ggml-org/llama.cpp).
2. Put the models under one folder and set `MODELS_DIR`: `indicbert/` (ai4bharat/IndicBERTv2-MLM-only), `muril/` (google/muril-base-cased), `e5small/` (intfloat/multilingual-e5-small), and the 4-bit GGUF files `gemma3-4b.gguf`, `qwen3-8b.gguf` and `llama3.2-3b.gguf`. SHA-256 values are in `docs/MODELS.md`.
3. Run `bash scripts/run_all.sh <path to llama-server> <MODELS_DIR>`.

Finished cells are skipped, so an interrupted run can be restarted.

## Add another LLM

```bash
python src/run_api.py                                             # asks step by step (on Windows: double-click RUN_LLM_LABELS.bat)
python src/run_api.py --provider gemini --model gemma-4-31b-it --dry-run    # number of requests and tokens, nothing is sent
python src/run_api.py --provider ollama --model gemma3:12b        # free, on your own computer
bash scripts/tables.sh                                            # the new model appears in every table once all 16 cells are done
```

It needs only Python, no packages. The key is typed at a hidden prompt or read from an environment variable and is never written to a file. Every reply is saved in `results/raw/api/<model>/`, with the model version the service reported, the date and the settings, so the run can be checked and continued after a stop. `tests/test_api.py` checks all of this against a fake server.

## Estimate the cost for your own project

```bash
python src/cost.py calc n=128 llm=0.05 w=250 r=2 t=15
```

`n` is the number of labels, `llm` the LLM cost per item in rupees, `w` the hourly wage, `r` the labels per item and `t` the seconds per label.

## Data and licences

Corpus texts are **not** included. The L3Cube corpora are CC BY-NC-SA 4.0; the Bengali corpora have their own terms, listed in `docs/DATA.md`. Some of the source texts are abusive. The code and saved results are public under the PolyForm Noncommercial License 1.0.0 (see `LICENSE`): free for research, teaching and other noncommercial use with the copyright notice kept; commercial use needs written permission. `CONTRIBUTING.md` has the rules for changes and `CITATION.cff` the citation.

## How this was made

The experiments, code and first draft were produced with Claude Opus 5.6 (Anthropic) working under the author's direction. `results/raw/frontier_labels.json` holds labels that the same model assigned with the gold labels hidden. The paper describes the limits of that arm.
