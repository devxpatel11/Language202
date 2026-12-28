#!/usr/bin/env bash
# Usage: run_all.sh <llama-server> <models-dir> [ext-dir]
set -e; S=$(realpath "$1"); export MODELS_DIR=$(realpath "$2"); EXT=$(realpath "${3:-ext}"); cd "$(dirname "$0")/../src"
CHECK=hi-news,en-news,ta-news,or-news,mr-hate,mr-sent
python prepare_data.py "$EXT"; python run_classical.py; python embed.py; python run_probe.py; python run_leak.py "$EXT"
for m in gemma3-4b qwen3-8b llama3.2-3b; do python run_llm.py "$S" "$MODELS_DIR/$m.gguf" $m --mode name; done
for mode in name-alt name-rev name-icl8; do python run_llm.py "$S" "$MODELS_DIR/gemma3-4b.gguf" gemma3-4b --mode $mode --cells $CHECK --n 200; done
python run_finetune.py --seeds 0,1 --budgets 16,32,64,256,1024; python run_finetune.py --seeds 2 --budgets 16,32,64,256; python run_finetune.py --seeds 0,1,2 --budgets 128 --cells mr-sent,mr-review,bn-hate,bn-sent
python run_finetune.py --model muril --seeds 0 --budgets 64,256 --cells $CHECK
bash ../scripts/tables.sh
