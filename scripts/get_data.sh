#!/usr/bin/env bash
set -e; mkdir -p "$1"; cd "$1"
for r in l3cube-pune/indic-nlp l3cube-pune/MarathiNLP rezacsedu/Bengali-Hate-Speech-Dataset banglanlp/bnlp-resources; do [ -d "$(basename $r)" ] || git clone --depth 1 "https://github.com/$r.git"; done
