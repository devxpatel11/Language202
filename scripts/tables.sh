#!/usr/bin/env bash
set -e; cd "$(dirname "$0")/../src"; for s in near_duplicates analyze resources small_class label_noise setfit_summary theory errors prompts cost simulate figures; do python "$s.py"; done; python label_review.py score; python simulate.py --plain
