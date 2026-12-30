# Which command makes which table and figure

Run `bash scripts/get_data.sh` once, then `bash scripts/tables.sh`. The second command recomputes everything below from the saved predictions, without training or calling a model (about 15 minutes on two cores).

| In the paper | Script | Output |
|---|---|---|
| Table 2 (tasks, duplicates, class sizes) | `src/prepare_data.py` | `results/audit.csv`, `data/splits/` |
| Table 3, Figures 1 and 2 (audit) | `src/run_leak.py`, `src/near_duplicates.py`, `src/figures.py` | `results/leak.csv`, `results/near_duplicates.csv` |
| Table 4, Figure 3, Tables C1 to C5 (scores) | `src/analyze.py` | `results/tables/curves.csv`, `llm.csv` |
| Tables 5 and C6, Figure 4 (break-even counts) | `src/analyze.py` | `results/tables/nstar.csv` |
| H1, H5, Figure 8 | `src/analyze.py`, `src/theory.py` | `h1.csv`, `h5.csv`, `cascade_routed.csv` |
| H2 | `src/resources.py` | `resources.csv` |
| H3, H4, Figure 5 (theory) | `src/theory.py` | `predictors.csv`, `powerlaw.csv`, `swap.csv`, `results/theory.json` |
| Table 6 (frontier labels) | `src/analyze.py` | `frontier.csv` |
| Figure 6 (error analysis) | `src/errors.py` | `errors.csv` |
| Table 7 (prompts) | `src/prompts.py` | `prompts.csv` |
| Section 6.7 (baseline settings) | `src/run_classical.py --tune`, `src/baseline_check.py` | `tune_classical.csv`, `baseline_check.csv` |
| Section 3.3 (class with one test item) | `src/small_class.py` | `small_class.csv` |
| Table 8, Figure 7 (cost) | `src/cost.py` | `cost.csv`, `cost_mc.csv` |
| Table E1 (interval coverage) | `src/simulate.py` | `simulation.csv` |

`python tests/recheck.py` recomputes the main numbers a second way, with scikit-learn, and compares them with the tables. `python -m pytest` runs the unit tests.

To make the predictions again from scratch, use `scripts/run_all.sh` (about 30 hours on two cores). `docs/MODELS.md` lists the exact model files.
