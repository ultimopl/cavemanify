#!/usr/bin/env python3
"""
Benchmark an OpenAI-compatible server on:
  1. GSM8K (openai/gsm8k, test split)
  2. MMLU-Pro STEM (TIGER-Lab/MMLU-Pro, test split, STEM categories)

Uses only Python stdlib + Hugging Face Datasets Server REST API (cached in /tmp/bench_cache).
"""
import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

CACHE_DIR = Path("/tmp/bench_cache")
STEM_CATS = ["biology", "chemistry", "computer science", "engineering", "math", "physics"]

CAVEMAN_SKILL_SYSTEM_PROMPT = (
    "Respond and think terse like smart caveman. All technical substance stay. Only fluff die.\n"
    "Rules:\n"
    "- Answer first, then brief reason. Kill ceremony: no greetings, hedging, pleasantries, recap, or 'Sure!'/'Let me'/'I need to'/'Wait'.\n"
    "- Short words. Fragments fine. Drop optional articles (a/an/the) when clear. NEVER drop not/never/no/only/except.\n"
    "- Keep code blocks, numbers, formulas, paths, and final answer format 100% verbatim.\n"
    "- Inside <think>, use ultra-terse telegraphic steps only. Never perform caveman ('me think', 'Caveman:')."
)


def fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int, where: str | None = None) -> list[dict]:
    if where:
        url = (
            "https://datasets-server.huggingface.co/filter?"
            + urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "where": where, "offset": offset, "length": length})
        )
    else:
        url = (
            "https://datasets-server.huggingface.co/rows?"
            + urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
        )
    req = urllib.request.Request(url, headers={"User-Agent": "cavemanify-bench/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    return [row["row"] for row in data["rows"]]


def load_gsm8k(n: int) -> list[dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"gsm8k_{n}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    rows = []
    offset = 0
    while len(rows) < n:
        batch = fetch_hf_rows("openai/gsm8k", "main", "test", offset, min(100, n - len(rows)))
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    cache.write_text(json.dumps(rows))
    return rows[:n]


def load_mmlu_pro_stem(n: int) -> list[dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"mmlu_pro_stem_balanced_{n}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    per_cat = max(1, (n + len(STEM_CATS) - 1) // len(STEM_CATS))
    buckets = []
    for cat in STEM_CATS:
        got = fetch_hf_rows("TIGER-Lab/MMLU-Pro", "default", "test", 0, per_cat, where=f'"category"=\'{cat}\'')
        buckets.append(got)
    rows = []
    for idx in range(per_cat):
        for b in buckets:
            if idx < len(b):
                rows.append(b[idx])
                if len(rows) >= n:
                    break
        if len(rows) >= n:
            break
    cache.write_text(json.dumps(rows))
    return rows[:n]


def ask(url: str, prompt: str, max_tokens: int = 2048, timeout: int = 180, system_prompt: str = "", temperature: float = 0.0) -> tuple[str, str, int, float, float]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    body = json.dumps({
        "model": "local",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    dt = time.time() - t0
    msg = (d.get("choices") or [{}])[0].get("message", {})
    ans = msg.get("content") or ""
    reas = msg.get("reasoning_content") or ""
    tim = d.get("timings") or {}
    tok = tim.get("predicted_n") or (d.get("usage") or {}).get("completion_tokens", 0)
    tps = tim.get("predicted_per_second") or (tok / max(dt, 1e-6))
    return ans, reas, int(tok), float(tps), dt


def parse_gsm8k_gold(answer_field: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", answer_field)
    return m.group(1).replace(",", "").strip() if m else ""


def extract_gsm8k_pred(text: str) -> str:
    for pat in [
        r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)",
        r"\\boxed\{\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)\s*\}",
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)",
    ]:
        ms = re.findall(pat, text, re.I)
        if ms:
            return ms[-1].replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else ""


def num_equal(a: str, b: str) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-4
    except Exception:
        return a == b and a != ""


def extract_choice(text: str, n_opts: int) -> str:
    letters = "ABCDEFGHIJ"[:n_opts]
    for pat in [
        rf"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([{letters}])\)?",
        rf"\\boxed\{{\s*\(?([{letters}])\)?\s*\}}",
        rf"\*\*([{letters}])\*\*",
        rf"(?:^|\n)\s*\(?([{letters}])\)?[\.\s]*$",
    ]:
        ms = re.findall(pat, text, re.I)
        if ms:
            return ms[-1].upper()
    ms = re.findall(rf"\b([{letters}])\b", text)
    return ms[-1].upper() if ms else ""


def run_gsm8k(url: str, n: int, system_prompt: str = "", retries: int = 0) -> dict:
    rows = load_gsm8k(n)
    correct = 0
    pass1 = 0
    total_wall = 0.0
    total_tok = 0
    items = []
    print(f"=== GSM8K (n={len(rows)}, retries={retries}, caveman_sys={bool(system_prompt)}) ===", flush=True)
    for i, r in enumerate(rows, 1):
        gold = parse_gsm8k_gold(r["answer"])
        prompt = (
            f"{r['question']}\n\n"
            "Solve step by step concisely and end with a single line: #### <number>"
        )
        ok = False
        first_ok = False
        item_tok = 0
        item_wall = 0.0
        pred = ""
        reas = ""
        tps = 0.0
        attempts = 0
        for att in range(retries + 1):
            attempts += 1
            temp = 0.0 if att == 0 else 0.7
            ans, reas, tok, tps, dt = ask(url, prompt, system_prompt=system_prompt, temperature=temp)
            pred = extract_gsm8k_pred(ans if ans.strip() else reas)
            item_tok += tok
            item_wall += dt
            if num_equal(pred, gold):
                ok = True
                if att == 0:
                    first_ok = True
                break
        pass1 += int(first_ok)
        correct += int(ok)
        total_wall += item_wall
        total_tok += item_tok
        items.append({"idx": i, "gold": gold, "pred": pred, "ok": ok, "pass1": first_ok, "attempts": attempts, "tok": item_tok, "tps": round(tps, 1), "wall_s": round(item_wall, 2), "reas_c": len(reas)})
        if i % 10 == 0 or i == len(rows):
            print(f"  [GSM8K] {i:3d}/{len(rows)} | pass@1={pass1}/{i} ({pass1/i*100:.1f}%) | retry={correct}/{i} ({correct/i*100:.1f}%) | wall={total_wall:.1f}s | last={tps:.1f} t/s", flush=True)
    return {
        "n": len(rows), "pass1": pass1, "pass1_acc": round(pass1 / len(rows) * 100, 2),
        "correct": correct, "acc": round(correct / len(rows) * 100, 2),
        "wall_s": round(total_wall, 1), "total_tok": total_tok,
        "avg_tps": round(total_tok / max(total_wall, 1e-6), 1), "items": items,
    }


def run_mmlu_pro_stem(url: str, n: int, system_prompt: str = "", retries: int = 0) -> dict:
    rows = load_mmlu_pro_stem(n)
    correct = 0
    pass1 = 0
    total_wall = 0.0
    total_tok = 0
    by_cat = {}
    items = []
    print(f"=== MMLU-Pro STEM (n={len(rows)}, retries={retries}, caveman_sys={bool(system_prompt)}) ===", flush=True)
    for i, r in enumerate(rows, 1):
        opts = r["options"]
        letters = "ABCDEFGHIJ"[:len(opts)]
        opts_txt = "\n".join(f"({letters[j]}) {opt}" for j, opt in enumerate(opts))
        prompt = (
            f"Question ({r['category']}):\n{r['question']}\n\n"
            f"Options:\n{opts_txt}\n\n"
            "Think concisely and end with: Answer: <letter>"
        )
        gold = r["answer"].strip().upper()
        ok = False
        first_ok = False
        item_tok = 0
        item_wall = 0.0
        pred = ""
        reas = ""
        tps = 0.0
        attempts = 0
        for att in range(retries + 1):
            attempts += 1
            temp = 0.0 if att == 0 else 0.7
            ans, reas, tok, tps, dt = ask(url, prompt, system_prompt=system_prompt, temperature=temp)
            pred = extract_choice(ans if ans.strip() else reas, len(opts))
            item_tok += tok
            item_wall += dt
            if pred == gold:
                ok = True
                if att == 0:
                    first_ok = True
                break
        pass1 += int(first_ok)
        correct += int(ok)
        total_wall += item_wall
        total_tok += item_tok
        cat = r["category"]
        by_cat.setdefault(cat, [0, 0])
        by_cat[cat][0] += int(ok)
        by_cat[cat][1] += 1
        items.append({"idx": i, "cat": cat, "gold": gold, "pred": pred, "ok": ok, "pass1": first_ok, "attempts": attempts, "tok": item_tok, "tps": round(tps, 1), "wall_s": round(item_wall, 2), "reas_c": len(reas)})
        if i % 10 == 0 or i == len(rows):
            print(f"  [MMLU-Pro STEM] {i:3d}/{len(rows)} | pass@1={pass1}/{i} ({pass1/i*100:.1f}%) | retry={correct}/{i} ({correct/i*100:.1f}%) | wall={total_wall:.1f}s | last={tps:.1f} t/s", flush=True)
    return {
        "n": len(rows), "pass1": pass1, "pass1_acc": round(pass1 / len(rows) * 100, 2),
        "correct": correct, "acc": round(correct / len(rows) * 100, 2),
        "wall_s": round(total_wall, 1), "total_tok": total_tok,
        "avg_tps": round(total_tok / max(total_wall, 1e-6), 1),
        "by_cat": {k: {"ok": v[0], "n": v[1], "acc": round(v[0]/v[1]*100, 1)} for k, v in sorted(by_cat.items())},
        "items": items,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://192.168.1.50:8089")
    ap.add_argument("--gsm8k-n", type=int, default=100)
    ap.add_argument("--mmlu-n", type=int, default=100)
    ap.add_argument("--caveman-skill", action="store_true", help="Inject JuliusBrussee/caveman skill as system prompt")
    ap.add_argument("--retries", type=int, default=0, help="Extra sampled retries (temp=0.7) on misses")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    sys_prompt = CAVEMAN_SKILL_SYSTEM_PROMPT if args.caveman_skill else ""
    res = {}
    if args.gsm8k_n > 0:
        res["gsm8k"] = run_gsm8k(args.url, args.gsm8k_n, system_prompt=sys_prompt, retries=args.retries)
    if args.mmlu_n > 0:
        res["mmlu_pro_stem"] = run_mmlu_pro_stem(args.url, args.mmlu_n, system_prompt=sys_prompt, retries=args.retries)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    for k, v in res.items():
        print(f"  {k:15s}: pass@1={v['pass1']}/{v['n']} ({v['pass1_acc']}%) | retry={v['correct']}/{v['n']} ({v['acc']}%) | wall={v['wall_s']}s | eff={v['avg_tps']} t/s")


if __name__ == "__main__":
    main()
