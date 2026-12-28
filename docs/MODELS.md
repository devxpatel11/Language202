# Models used

| Name in code | Source | File | SHA-256 |
|---|---|---|---|
| `indicbert` | huggingface.co/ai4bharat/IndicBERTv2-MLM-only | pytorch_model.bin | 6c2f5914e66cbf590f0a472a3b3d89f866885dc42296e73ffcb2186c147ece56 |
| `muril` | huggingface.co/google/muril-base-cased | pytorch_model.bin | e65e3b7aaa3ce16d23fc4218783efd0417880655f8f398e6cb1a111a0de0c95f |
| `e5small` | huggingface.co/intfloat/multilingual-e5-small | model.safetensors | 1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477 |
| `gemma3-4b` | Ollama library `gemma3:4b` (4-bit GGUF, model layer only) | gemma3-4b.gguf | f06e91e18fc74295d0c781bf91622508c75655e2c18ed869d52447ffe1e667e1 |
| `qwen3-8b` | Ollama library `qwen3:8b` (4-bit GGUF, model layer only) | qwen3-8b.gguf | a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f |
| `llama3.2-3b` | Ollama library `llama3.2:3b` (4-bit GGUF) | llama3.2-3b.gguf | dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff |

A Qwen3 4B build (SHA-256 3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f) was tried on development items only and excluded: it is a reasoning-only release. The Qwen3 8B build is the hybrid release, whose reasoning can be switched off.

## Where each LLM run was done

| Runs | Machine | llama.cpp |
|---|---|---|
| Gemma, 11 news cells, prompt variants and 8-shot | cloud workspace, 2 Xeon cores, 8 GB | commit a7309679 |
| Qwen3 8B, all 16 cells (28 Dec 2026) | cloud workspace, 2 Xeon cores, 8 GB | build a730967 |
| Gemma, 5 subjective cells; Llama, all 16 cells | laptop, Intel i7-13700H, 4 virtual cores | release b13728 |

Decoding is greedy, so the machine should not change the answers beyond rounding in tied cases.
Start the server with `--cache-ram 0`: the default prompt store grew until an 8 GB machine ran out of memory.
