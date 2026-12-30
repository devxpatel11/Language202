#!/usr/bin/env bash
set -e; cd "$(dirname "$0")/../src"; for s in near_duplicates analyze resources small_class theory errors prompts cost simulate figures; do python "$s.py"; done; python simulate.py --plain
