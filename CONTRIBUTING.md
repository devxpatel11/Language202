# Rules for this repository

This repository records the evidence behind a research paper, so its results must stay traceable.

1. Nobody pushes to `main` directly. Every change comes through a pull request, and the automatic tests must pass.
2. History on `main` is never rewritten, and `main` is never deleted. Release tags are never moved or deleted.
3. Files in `results/raw/` are never edited by hand. A new run adds files; it does not replace old ones silently.
4. Every change to the design or the analysis is written into `docs/PROTOCOL.md`, with its date and the reason.
5. No text from the source corpora, no API keys and no personal data may be committed.
6. Only the owner (@devxpatel11) merges. Reports of errors are welcome as issues.

Use is governed by `LICENSE`: research, teaching and other noncommercial use is allowed, with the copyright notice kept. Commercial use needs written permission from the author.
