# Analysis protocol (written 27 Dec 2026)

This is a dated internal protocol, not an external pre-registration. When it was written, the small-model curves (A1-A3) had been seen, and the runner had printed Llama 3.2 accuracy for two cells (Bengali and English news). No other test-set LLM or fine-tuning score had been seen.

* Cells: 16 (11 news-topic, 5 subjective). Test: 400 items per cell, fixed; every method is scored on the same items.
* Metric: macro-F1 over the full label set (primary); accuracy; ECE.
* Small-model arms: A1 TF-IDF + logistic regression; A2 TF-IDF + complement NB; A3 frozen e5-small + logistic regression; A4 fine-tuned IndicBERT v2.
* LLM arms: local open models through llama.cpp, category-name answer under a grammar. The answer format was chosen on 40 held-out pool items in 4 cells.
* Break-even n*: smallest n at which the learning curve reaches F_LLM - 0.01. Curves are monotone (isotonic) in log2 n and interpolated linearly in log2 n. Not reached within the largest budget = censored.
* Uncertainty: joint bootstrap over test items and seeds, 2,000 resamples. Holm correction across cells.
* Hypotheses H1-H5 as in the design document, adapted to what was run; every deviation is listed in the paper.
