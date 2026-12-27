#!/usr/bin/env bash
set -e; cd "$(dirname "$0")/../src"; for s in analyze theory errors cost figures; do python "$s.py"; done
