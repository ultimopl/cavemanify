# Cavemanify — Universal Attention-Only Thinking Compression

Automates Caveling's trick (**−40% to −60% thinking tokens**, zero MoE expert retraining) for **any** open-weight reasoning model (`Qwen3.8-35B-A3B Distill`, `Gemma 4 26B-A4B`, `RingLoop-16B-A1.4B`, etc.), with optional translation (e.g. `pt-BR`).

## 3-Step Workflow

### 1. Collect & Compress Traces (runs locally against your BC-250)
Start your target model on BC-250 (`llama-server --port 8080`), then run:

```bash
python3 1_collect_and_compress.py \
  --prompts prompts.jsonl \
  --out train_caveman.jsonl \
  --target-url http://192.168.1.50:8080/v1 \
  --compressor-url http://192.168.1.50:8080/v1 \
  --lang en   # or --lang pt-BR
```

### 2. Train Attention-Only QLoRA (~20–40 min on 1 rented GPU, ~$1–$3)
Freezes 100% of MoE FFN experts and embeddings; trains only `q_proj, k_proj, v_proj, o_proj`.

- **Qwen3.8-35B-A3B Distill:**
  ```bash
  python3 2_train_attn_lora.py \
    --model empero-ai/Qwen3.8-35B-A3B-Distill \
    --data train_caveman.jsonl --out ./qwen38-caveman-lora \
    --think-open "<think>" --think-close "</think>"
  ```
- **Gemma 4 26B-A4B:**
  ```bash
  python3 2_train_attn_lora.py \
    --model google/gemma-4-26b-a4b-it \
    --data train_caveman.jsonl --out ./gemma4-caveman-lora \
    --think-open "<|thought|>" --think-close "<|/thought|>"
  ```

### 3. Deploy on Any Existing BC-250 Quant (IQ2_M, IQ3_S, Q4_K_M, Ora)

- **Instant toggle (`--lora`, works directly on `Qwen3.8-35B-A3B-IQ2_M.gguf` without re-quantizing):**
  ```bash
  python3 3_deploy_gguf.py lora \
    --llama-cpp ~/src/llama-mainline \
    --base empero-ai/Qwen3.8-35B-A3B-Distill \
    --adapter ./qwen38-caveman-lora \
    --out qwen38-caveman-lora.gguf

  # Run on BC-250 (use :0.7 to dial caveman strength down if needed):
  llama-server -m Qwen3.8-35B-A3B-IQ2_M.gguf --lora qwen38-caveman-lora.gguf
  ```
- **Permanent zero-overhead graft (if you merged the LoRA into a Q8_0 donor GGUF):**
  ```bash
  python3 3_deploy_gguf.py graft \
    --target base_quant.gguf --donor caveman_donor.gguf --out caveman_hybrid.gguf
  ```
