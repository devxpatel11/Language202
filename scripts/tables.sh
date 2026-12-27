#!/usr/bin/env bash
set -e; cd "$(dirname "$0")/../src"; for s in analyze theory errors prompts cost simulate figures; do python "$s.py"; done
