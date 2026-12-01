#!/usr/bin/env python3
"""
Stage 1: Collect (prompt, reasoning, answer) traces from any OpenAI-compatible server
(e.g. BC-250 llama-server) and compress ONLY the reasoning block into ultra-terse
caveman/telegraphic notes.

Usage:
  python3 1_collect_and_compress.py \
    --prompts prompts.jsonl \
    --out train_caveman.jsonl \
    --target-url http://192.168.1.50:8080/v1 \
    --compressor-url http://192.168.1.50:8080/v1 \
    --lang en
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

COMPRESS_SYSTEM = (
    "You compress AI chain-of-thought reasoning into ultra-terse caveman/telegraphic notes.\n"
    "Rules:\n"
    "- Output ONLY the compressed reasoning text (no preamble, no markdown fences, no commentary).\n"
    "- Drop articles (a/an/the), filler, politeness, self-talk ('Let me think', 'Wait', 'Okay'), and dead-end retries.\n"
    "- Keep EVERY equation, variable name, edge case, constraint, and logical step needed to reach the answer.\n"
    "- Target 40-60% fewer words than the input.\n"
)


def chat(base_url: str, messages: list, max_tokens: int = 4096, temperature: float = 0.2, api_key: str = "") -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": temperature}).encode()
    req = urllib.request.Request(url, body, headers)
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.load(resp)
    return d["choices"][0]["message"]


def load_prompts(path: Path) -> list[str]:
    prompts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            obj = json.loads(line)
            prompts.append(obj["prompt"])
        else:
            prompts.append(line)
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, type=Path, help="JSONL ({'prompt': ...}) or plain text (1 per line)")
    ap.add_argument("--out", required=True, type=Path, help="Output JSONL for Stage 2 LoRA training")
    ap.add_argument("--target-url", default="http://127.0.0.1:8080/v1", help="Target model OpenAI-compatible base URL")
    ap.add_argument("--compressor-url", default="", help="Compressor LLM base URL (defaults to --target-url)")
    ap.add_argument("--api-key", default="", help="Optional API key for compressor URL")
    ap.add_argument("--min-reduction", type=float, default=0.25, help="Min char reduction ratio to keep (default 0.25)")
    ap.add_argument("--lang", default="en", help="Language for compressed thinking (e.g. 'en' or 'pt-BR')")
    args = ap.parse_args()

    comp_url = args.compressor_url or args.target_url
    prompts = load_prompts(args.prompts)
    done = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["prompt"])

    comp_sys = COMPRESS_SYSTEM
    if args.lang.lower() != "en":
        comp_sys += f"- Write the compressed telegraphic notes in {args.lang}.\n"

    kept = 0
    with args.out.open("a", encoding="utf-8") as fout:
        for idx, prompt in enumerate(prompts, 1):
            if prompt in done:
                continue
            try:
                msg = chat(args.target_url, [{"role": "user", "content": prompt}], max_tokens=4096, temperature=0.3)
            except Exception as e:
                print(f"[{idx}/{len(prompts)}] target error: {e}", file=sys.stderr)
                continue

            reasoning = (msg.get("reasoning_content") or "").strip()
            answer = (msg.get("content") or "").strip()
            if not reasoning or not answer:
                print(f"[{idx}/{len(prompts)}] skipped (missing reasoning or answer)")
                continue

            try:
                cmsg = chat(
                    comp_url,
                    [
                        {"role": "system", "content": comp_sys},
                        {"role": "user", "content": f"Compress this reasoning:\n\n{reasoning}"},
                    ],
                    max_tokens=2048,
                    temperature=0.1,
                    api_key=args.api_key,
                )
                compressed = (cmsg.get("content") or "").strip()
            except Exception as e:
                print(f"[{idx}/{len(prompts)}] compressor error: {e}", file=sys.stderr)
                continue

            red = 1.0 - (len(compressed) / max(1, len(reasoning)))
            if not compressed or red < args.min_reduction:
                print(f"[{idx}/{len(prompts)}] rejected (reduction={red:.1%})")
                continue

            rec = {
                "prompt": prompt,
                "reasoning_orig_chars": len(reasoning),
                "reasoning_caveman": compressed,
                "answer": answer,
                "reduction": round(red, 3),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            kept += 1
            print(f"[{idx}/{len(prompts)}] kept: {len(reasoning)} -> {len(compressed)} chars (-{red:.0%})")

    print(f"Done. Added {kept} compressed traces to {args.out}")


if __name__ == "__main__":
    main()
