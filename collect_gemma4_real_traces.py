#!/usr/bin/env python3
"""Stage 1 (v2): Collect REAL Gemma-4-authored Caveman <thought> scratchpads on bc250.

For each verified C / Raylib C / Python example (from gemma4_caveman_coding.jsonl),
asks base Gemma 4 26B-A4B to produce a dense, telegraphic, real-step Caveman
reasoning trace (~150-350 tokens) capturing actual invariants, edge cases, data
structures, and API details — in Gemma 4's own native token distribution.

Adaptive length:
  - 1★ easy tasks: keep compact (~60-100 tok)
  - 2★..4★ harder tasks: real Gemma-4-authored 150-350 tok algorithmic scratchpad
"""
import argparse
import json
import random
import time
import urllib.request
from pathlib import Path

SYSTEM_PROMPT = (
    "You write ultra-dense, telegraphic engineering scratchpad notes (caveman style: "
    "fragments, arrows ->, symbols, zero filler prose, no greetings, no markdown fences). "
    "Keep EVERY real technical detail: struct fields, edge cases, pointer/index invariants, "
    "exact library API names, complexity, and gotchas. Target 120 to 260 words."
)


def ask_gemma(port: int, prompt: str, code: str, lang: str, max_tokens: int = 420) -> str:
    user_msg = (
        f"Task: {prompt}\n\n"
        f"Reference {lang} solution:\n{code[:4500]}\n\n"
        f"Write the dense caveman-style internal thinking scratchpad a senior engineer "
        f"would jot down BEFORE coding this solution from scratch. Include key structs/types, "
        f"algorithm steps, edge cases, and gotchas. Output ONLY the raw scratchpad notes."
    )
    body = json.dumps({
        "model": "local",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.3,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    # Strip any accidental markdown fences or <thought> wrappers
    for tok in ("```", "<|channel>thought", "<channel|>", "<think>", "</think>"):
        text = text.replace(tok, "")
    return text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--n-real", type=int, default=260, help="Number of 2★..4★ samples to distill real Gemma-4 traces for")
    ap.add_argument("--n-easy", type=int, default=240, help="Number of 1★..2★ compact samples to mix in")
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.in_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(123)

    # Stratify real-trace candidates across Raylib C, C, Python (preferring 2★..4★)
    by_lang = {"raylib_c": [], "c": [], "python": [], "general": []}
    for r in rows:
        lg = r["lang"] if r["lang"] in by_lang else "general"
        by_lang[lg].append(r)

    hard_pool = []
    # Take up to 90 Raylib C, 90 C, 80 Python (all 2★..4★ first) + all general
    for lg, quota in (("raylib_c", 90), ("c", 90), ("python", 80), ("general", 15)):
        cands = [r for r in by_lang[lg] if r["difficulty"] >= 2]
        rng.shuffle(cands)
        hard_pool.extend(cands[:quota])
    rng.shuffle(hard_pool)
    hard_pool = hard_pool[: args.n_real]

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support if partially collected
    done_ids = set()
    existing = []
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_ids.add(obj["id"])
                existing.append(obj)
        print(f"Resuming: {len(done_ids)} already collected", flush=True)

    t0 = time.time()
    collected = list(existing)
    with out_path.open("a", encoding="utf-8") as fout:
        for i, r in enumerate(hard_pool, 1):
            if r["id"] in done_ids:
                continue
            try:
                trace = ask_gemma(args.port, r["prompt"], r["answer"], r["lang"])
            except Exception as e:
                print(f"[{i}/{len(hard_pool)}] ERR {r['id']}: {e}", flush=True)
                continue
            if len(trace) < 120:
                print(f"[{i}/{len(hard_pool)}] SKIP short ({len(trace)}c) {r['id']}", flush=True)
                continue
            rec = dict(r)
            rec["think"] = trace
            rec["trace_source"] = "gemma4_real"
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done_ids.add(r["id"])
            collected.append(rec)
            if i % 10 == 0 or i == len(hard_pool):
                el = time.time() - t0
                rate = i / max(el, 1e-3)
                eta = (len(hard_pool) - i) / max(rate, 1e-3)
                print(
                    f"[{i}/{len(hard_pool)}] collected={len(collected)} last={len(trace)}c "
                    f"elapsed={el:.0f}s eta={eta:.0f}s",
                    flush=True,
                )

    # Append compact 1★ samples (adaptive length: short thinking for easy tasks!)
    easy_pool = [r for r in rows if r["id"] not in done_ids and r["difficulty"] == 1]
    rng.shuffle(easy_pool)
    easy_pick = easy_pool[: args.n_easy]
    with out_path.open("a", encoding="utf-8") as fout:
        for r in easy_pick:
            rec = dict(r)
            rec["trace_source"] = "compact_easy"
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            collected.append(rec)

    # Re-write curriculum-sorted final file (1★ -> 4★)
    collected.sort(key=lambda x: (x["difficulty"], x["id"]))
    with out_path.open("w", encoding="utf-8") as fout:
        for r in collected:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    real_rows = [r for r in collected if r.get("trace_source") == "gemma4_real"]
    easy_rows = [r for r in collected if r.get("trace_source") == "compact_easy"]
    avg_real = sum(len(r["think"]) for r in real_rows) / max(1, len(real_rows))
    avg_easy = sum(len(r["think"]) for r in easy_rows) / max(1, len(easy_rows))
    print(
        f"DONE! Total={len(collected)} (real={len(real_rows)} avg={avg_real:.0f}c, "
        f"easy={len(easy_rows)} avg={avg_easy:.0f}c) -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
