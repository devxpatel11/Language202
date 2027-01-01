# Analysis protocol (written 27 Dec 2026)

This is a dated internal protocol, not an external pre-registration. When it was written, the small-model curves (A1-A3) had been seen, and the runner had printed Llama 3.2 accuracy for two cells (Bengali and English news). No other test-set LLM or fine-tuning score had been seen.

* Cells: 16 (11 news-topic, 5 subjective). Test: 400 items per cell, fixed; every method is scored on the same items.
* Metric: macro-F1 over the full label set (primary); accuracy; ECE.
* Small-model arms: A1 TF-IDF + logistic regression; A2 TF-IDF + complement NB; A3 frozen e5-small + logistic regression; A4 fine-tuned IndicBERT v2.
* LLM arms: local open models through llama.cpp, category-name answer under a grammar. The answer format was chosen on 40 held-out pool items in 4 cells.
* Break-even n*: smallest n at which the learning curve reaches F_LLM - 0.01. Curves are monotone (isotonic) in log2 n and interpolated linearly in log2 n. Not reached within the largest budget = censored.
* Uncertainty: joint bootstrap over test items and seeds, 2,000 resamples. Holm correction across cells.
* Hypotheses H1-H5 as in the design document, adapted to what was run; every deviation is listed in the paper.

## Changes after this protocol was written (28 Dec 2026)

* A simulation with a known true answer (`src/simulate.py`) showed that four fine-tuning budgets biased n* upwards and that resampling all of three training draws gave intervals that were too narrow. Budgets 32 (all cells) and 128 (four subjective cells) were added, and the bootstrap now redraws S-1 of S training draws. Both changes were made because of the simulation, not because of their effect on the results; the median n* of the encoder against Gemma was 36 before and 34 after.
* MuRIL was run on six cells as a check, with two draws because one run collapsed.

## Second set of changes (28 Dec 2026, 16:22 IST, written before any test score of the new models was seen)

* A second capable open model, Qwen3 8B (Ollama library `qwen3:8b`, 4-bit), is added on all 16 cells and all 400 test items, with the same prompt, greedy decoding and grammar as Gemma 3 4B and with its reasoning switched off by an empty reasoning block. On 40 held-out pool items in each of three cells it gave valid names every time (accuracy 0.60 hi-news, 0.60 ta-news, 0.73 bn-hate). It will be reported whatever the test scores are.
* Gemma 3 4B stays the main zero-shot reference. n* is reported against each model separately and against the better of the open models in each cell.
* Hosted models are run with `src/run_api.py`: same prompt, one item per request, temperature 0 where the service accepts it, the least hidden reasoning it accepts, no grammar. A reply that names no category, or more than one, counts as wrong. Any hosted model that is run on all 16 cells is reported.
* The 100-item labels made in an interactive session stay in the paper only as a secondary arm once a repeatable hosted run on all 400 items exists.

## After the Qwen3 8B run (29 Dec 2026)

* All 6,400 answers were valid. No cell was rerun and no setting was changed after the first test score.
* H1 now uses the best of three local models, which is stricter: 14 of 16 cells instead of 15.
* H2 is tested against both capable models with permutation p values and a Holm correction over the six tests (`src/resources.py`). One uncorrected p value is 0.02 (encoder against Qwen); corrected it is 0.14.
* Routing results for the frozen-embedding recipe, computed before but not reported, are now in the paper because they differ from the encoder's.
* No hosted model had been run when this entry was written (Gemma 4 31B followed, see below).

## Planned next run (written 30 Dec 2026, before the run)

* No budget is available for a paid model. The repeatable hosted run will use Gemma 4 31B (`gemma-4-31b-it`), an open-weight model, on Google AI Studio's free tier: all 16 cells, 400 items, same prompt, temperature 0, lowest reasoning level. It will be reported whatever it scores.
* The 100-item Claude labels stay in the paper as a secondary arm with their stated limits.

## Checks added on 31 Dec 2026, after all results above were known

* TF-IDF settings had been fixed without tuning. A check on development items and a rerun with C = 100 are reported (`src/run_classical.py --tune`, `src/baseline_check.py`). The settings used in the main tables were not changed.
* One Marathi news class has a single test item. n* was recomputed without it (`src/small_class.py`).
* A page for human labels on the first 100 items of each task was added (`human/`). No human labels have been collected yet.

## Two more checks, written on 31 Dec 2026 before they were run

* **SetFit** (`src/run_setfit.py`): contrastive fine-tuning of the same sentence encoder as the frozen recipe, on six cells (bn-hate, en-news, hi-news, mr-hate, or-news, ta-news), 16 and 64 labels, up to three draws, the same draws as the other recipes. Published default settings, no tuning. Word embeddings are frozen to make the run possible on two processor cores. It is reported whatever it scores.
* **Label errors** (`src/label_noise.py`): how far n* moves (a) if 5, 10 or 20% of the test labels are replaced by a random other class, and (b) if 10, 25 or 50% of the items on which Gemma and Qwen give the same answer against the gold label are assumed to be errors in the gold label and corrected to that answer. (b) is deliberately favourable to the LLMs. n* is computed on macro-F1 with the margin of 0.01 as everywhere else.
* No labels made by an AI system will be described as human labels.

## Blind review of disputed labels by an AI system (written 31 Dec 2026, before any item was read)

* Items: 20 per cell (320 in all), drawn at random from the test items on which Gemma and Qwen give the same answer against the gold label.
* The reviewer is Claude Opus 5.6 in an interactive session, the system that also made the frontier labels. **These are not human labels** and will never be described as such. One pass, no changes after scoring.
* For each item it sees the text and two category names, the gold label and the LLMs' shared answer, in random order and without being told which is which. It answers 1 (only the first fits), 2 (only the second fits), B (both are defensible) or N (neither fits).
* Reported: the share of each answer after unblinding, with 95% bootstrap intervals over items within cells. Known bias: a language model may side with other language models, so the share in favour of the LLMs is read as an upper estimate of gold errors. It is used only to judge which of the label-error scenarios in `src/label_noise.py` is plausible.

## Fourth zero-shot model, written on 1 Jan 2027 before any of its scores were looked at

* Gemma 4 31B (`gemma-4-31b-it`) through Google's free programming interface, `src/run_api.py`, same prompt and the same 400 items per cell as the local models, temperature 0, lowest reasoning setting the service accepts ("minimal"). The run began on 31 Dec 2026, stopped after 4,925 items and was resumed on 1 Jan 2027. At that point only the number of replies and whether they could be read had been checked.
* It is reported in all 16 cells whatever it scores: macro-F1 with intervals, n* for every recipe, errors on place-based classes, and the cascade. It is an addition and does not enter H1, which was planned for the local models; the same comparison against it is reported as unplanned.
* H2 now has nine tests (three LLMs, three recipes) and the Holm correction is over all nine.
* Equation (2) is checked again by predicting n* against this model from the curves already fitted.
* The label-error scenarios are run against it with the same disputed items as before (those on which Gemma 3 4B and Qwen3 8B agree against the gold label).

Added on 1 Jan 2027 after the scores of Gemma 4 31B were seen: the rank correlation between n* and the distance from the LLM to the small model's score at the largest budget (`order` in `results/theory.json`). It is reported as unplanned.
