#!/usr/bin/env python3
"""Universal On-Policy Rollout & Sentence-Ablation CoT Pruner (Cavemanify).

Works against any OpenAI-compatible inference server (llama-server on BC-250,
vLLM on Colab, etc.) with automatic KV-prefix reuse:

  Stage 1 (Rollout & Verify):
    - Generates 1 greedy + up to (k-1) sampled attempts per prompt.
    - Verifies each attempt automatically (math / MCQ / Python / C).
    - Keeps the shortest verified single-attempt trace and longest verified trace.

  Stage 2 (Sentence-Ablation CoT Pruning with Frozen Prompt KV):
    - Splits the verified CoT into logical sentences/steps.
    - Pass A: drops obvious backtracking/filler sentences in one shot.
    - Pass B: coarse-to-fine (chunk -> single sentence) delta-debugging drops.
    - For every candidate pruned CoT, sends the exact prompt prefix + pruned CoT
      + closing think tag to /v1/completions (reusing the prompt's cached KV)
      and regenerates ONLY the final answer. Keeps the cut iff still verified.

Outputs:
  - <out-dir>/sft.jsonl       (universal messages format for caveman_train_colab.py)
  - <out-dir>/dpo_pairs.jsonl (chosen=pruned, rejected=longest_original)
  - <out-dir>/ablation_log.jsonl (per-prompt metrics, resume-safe)
  - <out-dir>/summary.json    (aggregate stats)
"""
import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CACHE_DIR = Path("/tmp/caveman_ablate_cache")
STEM_CATS = ["biology", "chemistry", "computer science", "engineering", "math", "physics"]

FILLER_PATTERNS = [
    re.compile(r"^\s*(?:wait|hold on|hmm+|uh+|let me (?:double[- ]?check|re-?check|verify|check again|think again|re-?read)|actually,?\s+(?:wait|let me)|just to be sure|to double[- ]?check|let's double[- ]?check|let's verify|sanity check)", re.I),
]

CAVEMAN_SKILL_SYSTEM_PROMPT = (
    "Respond and think terse like smart caveman. All technical substance stay. Only fluff die.\n"
    "Rules:\n"
    "- Answer first, then brief reason. Kill ceremony: no greetings, hedging, pleasantries, recap, or 'Sure!'/'Let me'/'I need to'/'Wait'.\n"
    "- Short words. Fragments fine. Drop optional articles (a/an/the) when clear. NEVER drop not/never/no/only/except.\n"
    "- Keep code blocks, numbers, formulas, paths, and final answer format 100% verbatim.\n"
    "- Inside <think>, use ultra-terse telegraphic steps only. Never perform caveman ('me think', 'Caveman:')."
)

CHATTY_PROSE_RE = re.compile(
    r"\b(?:okay,|alright,|the user asked|i need to|let me|i think|i recall|i should|we need to|let's check|double[- ]?check|hmm+)\b",
    re.I,
)


def is_caveman_terse(terse_cot: str, orig_cot: str) -> bool:
    """Verify that a rewritten CoT actually uses terse caveman-style phrasing (no chatty filler, genuinely compressed)."""
    t = terse_cot.strip()
    if not t or len(t) < 10:
        return False
    if len(t) >= len(orig_cot) * 0.92:
        return False
    if CHATTY_PROSE_RE.search(t):
        return False
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    avg_words = sum(len(ln.split()) for ln in lines) / max(len(lines), 1)
    return avg_words <= 18.0


def verify_caveman_style_llm(api_base: str, model: str, cand_cot: str, think_open: str, think_close: str) -> bool:
    """Use the local model itself to verify that cand_cot has NO chatty prose/filler (caveman-terse)."""
    judge_prompt = (
        "Does the text below contain chatty filler, greetings, or conversational first-person narration "
        "(such as 'Okay', 'Let me', 'I need to', 'I think', 'Wait')?\n"
        "Answer ONLY 'YES' or 'NO'.\n\n"
        f"Text:\n{cand_cot}"
    )
    try:
        prefix = render_prompt_prefix(api_base, judge_prompt)
        out, _ = complete_from_pruned_cot(api_base, model, prefix, "", think_open, think_close, max_tokens=8, timeout=30)
        return out.strip().upper().startswith("NO")
    except Exception:
        return True  # fall back to heuristic check if judge call fails


def terse_rewrite_cot(
    api_base: str,
    model: str,
    task: dict,
    prompt_prefix: str,
    pruned_cot: str,
    pruned_ans: str,
    think_open: str,
    think_close: str,
    answer_max_tokens: int = 640,
    llm_style_check: bool = True,
) -> tuple[str, str, bool]:
    """Rewrite pruned CoT into telegraphic caveman-style notes and verify via local LLM style check + frozen-KV answer check."""
    if len(pruned_cot.strip()) < 25:
        return pruned_cot, pruned_ans, False
    rewrite_prompt = (
        "Compress the reasoning below into ultra-terse caveman-style telegraphic notes.\n"
        "Rules:\n"
        "- Drop ALL filler, greetings, and first-person narration (NO 'Okay', 'I need to', 'Let me', 'Wait', 'We are given').\n"
        "- Use short lines with symbols, equations, arrows (->), or terse key phrases only.\n"
        "- Keep every number, formula, or logical fact needed to reach the answer.\n"
        "- Output ONLY the compressed notes, no HTML tags, no extra commentary.\n\n"
        f"Reasoning:\n{pruned_cot}"
    )
    ans_budget = 896 if task["verifier"] in ("python", "c") else answer_max_tokens
    rw_prefix = render_prompt_prefix(api_base, rewrite_prompt)
    for temp in (0.0, 0.4):
        try:
            if rw_prefix.rstrip().endswith(think_open):
                sep = "" if rw_prefix.endswith("\n") else "\n"
                full_rw = f"{rw_prefix}{sep}{think_close}\n"
            else:
                full_rw = f"{rw_prefix}{think_open}\n{think_close}\n"
            d = http_post(
                f"{api_base}/v1/completions",
                {
                    "model": model,
                    "prompt": full_rw,
                    "max_tokens": max(128, len(pruned_cot) // 2 + 64),
                    "temperature": temp,
                    "cache_prompt": True,
                },
                timeout=90,
            )
            cand = (d.get("choices") or [{}])[0].get("text") or ""
        except Exception:
            continue

        cand = re.sub(r"^\s*<br\s*/?>\s*", "", cand, flags=re.I)
        cand = re.sub(r"\s*<br\s*/?>\s*$", "", cand, flags=re.I)
        cand = cand.strip().strip("`").strip()
        if not is_caveman_terse(cand, pruned_cot):
            continue
        if llm_style_check and not verify_caveman_style_llm(api_base, model, cand, think_open, think_close):
            continue
        try:
            ans, _ = complete_from_pruned_cot(
                api_base, model, prompt_prefix, cand, think_open, think_close, max_tokens=ans_budget
            )
        except Exception:
            continue
        if verify_answer(task, ans):
            return cand, ans, True
    return pruned_cot, pruned_ans, False

# Built-in verifiable Python & C coding prompts (disjoint from eval_code_langs.py)
BUILTIN_CODE_TASKS = [
    {
        "id": "py_rle",
        "verifier": "python",
        "prompt": "Write a Python function `rle_encode(s: str) -> str` that performs run-length encoding (e.g. 'aaabbc' -> 'a3b2c1', '' -> ''). Return only a ```python code block.",
        "test": "assert rle_encode('') == ''\nassert rle_encode('a') == 'a1'\nassert rle_encode('aaabbc') == 'a3b2c1'\nassert rle_encode('abcd') == 'a1b1c1d1'\n",
    },
    {
        "id": "py_merge_intervals",
        "verifier": "python",
        "prompt": "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping intervals and returns them sorted by start. Return only a ```python code block.",
        "test": "assert merge_intervals([]) == []\nassert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n",
    },
    {
        "id": "py_balanced_brackets",
        "verifier": "python",
        "prompt": "Write a Python function `is_balanced(s: str) -> bool` that checks whether brackets `()[]{}` in string `s` (ignoring other chars) are properly nested and balanced. Return only a ```python code block.",
        "test": "assert is_balanced('') is True\nassert is_balanced('([a+b]*{c})') is True\nassert is_balanced('([)]') is False\nassert is_balanced('(((') is False\nassert is_balanced(']') is False\n",
    },
    {
        "id": "py_lru_cache",
        "verifier": "python",
        "prompt": "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (returns -1 if missing), and `put(self, key: int, value: int) -> None` in O(1) average time. Return only a ```python code block.",
        "test": "c = LRUCache(2)\nc.put(1, 1); c.put(2, 2)\nassert c.get(1) == 1\nc.put(3, 3)\nassert c.get(2) == -1\nc.put(4, 4)\nassert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4\n",
    },
    {
        "id": "py_topo_sort",
        "verifier": "python",
        "prompt": "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` returning a valid topological order of nodes `0..n-1` for directed edges `(u, v)`, or `[]` if a cycle exists. Return only a ```python code block.",
        "test": "o = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])\nassert len(o) == 4 and set(o) == {0,1,2,3} and o.index(0) < o.index(1) < o.index(3) and o.index(0) < o.index(2) < o.index(3)\nassert topo_sort(2, [(0,1),(1,0)]) == []\n",
    },
    {
        "id": "py_coin_change",
        "verifier": "python",
        "prompt": "Write a Python function `min_coins(coins: list[int], amount: int) -> int` returning the fewest coins needed to make `amount`, or `-1` if impossible. Return only a ```python code block.",
        "test": "assert min_coins([1,2,5], 11) == 3\nassert min_coins([2], 3) == -1\nassert min_coins([1], 0) == 0\nassert min_coins([1,3,4], 6) == 2\n",
    },
    {
        "id": "py_flatten",
        "verifier": "python",
        "prompt": "Write a Python function `flatten(lst)` that recursively flattens arbitrarily nested lists/tuples into a single flat list. Return only a ```python code block.",
        "test": "assert flatten([1, [2, (3, [4]), 5], []]) == [1, 2, 3, 4, 5]\nassert flatten([]) == []\n",
    },
    {
        "id": "py_eval_rpn",
        "verifier": "python",
        "prompt": "Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/` (integer division truncating toward zero). Return only a ```python code block.",
        "test": "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22\n",
    },
    {
        "id": "c_binary_search",
        "verifier": "c",
        "prompt": "Write a C function `int lower_bound(const int *a, int n, int target)` returning the smallest index `i` in `0..n` where `a[i] >= target` (or `n` if all elements are `< target`). Return only a ```c code block (no `main`).",
        "test": "#include <assert.h>\nint main(void){ int a[]={1,3,3,5,8}; assert(lower_bound(a,5,0)==0); assert(lower_bound(a,5,3)==1); assert(lower_bound(a,5,4)==3); assert(lower_bound(a,5,9)==5); return 0; }\n",
    },
    {
        "id": "c_ring_buffer",
        "verifier": "c",
        "prompt": "Write a C fixed-size int ring buffer with `typedef struct { int buf[16]; int head, tail, count; } RingBuf;`, `void rb_init(RingBuf *r)`, `int rb_push(RingBuf *r, int v)` (returns 1 on success, 0 if full), and `int rb_pop(RingBuf *r, int *out)` (returns 1 on success, 0 if empty). Return only a ```c code block (no `main`).",
        "test": "#include <assert.h>\nint main(void){ RingBuf r; rb_init(&r); int x=0; assert(rb_pop(&r,&x)==0); for(int i=0;i<16;i++) assert(rb_push(&r,i)==1); assert(rb_push(&r,99)==0); for(int i=0;i<16;i++){ assert(rb_pop(&r,&x)==1 && x==i); } assert(rb_pop(&r,&x)==0); return 0; }\n",
    },
    {
        "id": "c_gcd_lcm",
        "verifier": "c",
        "prompt": "Write C functions `long long my_gcd(long long a, long long b)` (always non-negative) and `long long my_lcm(long long a, long long b)` (returns 0 if either is 0, non-negative, avoiding intermediate overflow by dividing first). Return only a ```c code block (no `main`).",
        "test": "#include <assert.h>\nint main(void){ assert(my_gcd(48,18)==6); assert(my_gcd(-12,8)==4); assert(my_gcd(0,7)==7); assert(my_lcm(12,18)==36); assert(my_lcm(0,5)==0); return 0; }\n",
    },
    {
        "id": "c_reverse_words",
        "verifier": "c",
        "prompt": "Write a C function `void reverse_words(char *s)` that reverses the order of words in-place in a null-terminated single-space-separated string (e.g., \"hello world foo\" -> \"foo world hello\"). Return only a ```c code block (no `main`).",
        "test": "#include <assert.h>\n#include <string.h>\nint main(void){ char a[]=\"hello world foo\"; reverse_words(a); assert(strcmp(a,\"foo world hello\")==0); char b[]=\"single\"; reverse_words(b); assert(strcmp(b,\"single\")==0); return 0; }\n",
    },
]


# ---------------------------------------------------------------------------
# Dataset loaders (disjoint from test benchmarks!)
# ---------------------------------------------------------------------------
def fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int, where: str | None = None) -> list[dict]:
    if where:
        url = "https://datasets-server.huggingface.co/filter?" + urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "where": where, "offset": offset, "length": length}
        )
    else:
        url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
        )
    req = urllib.request.Request(url, headers={"User-Agent": "cavemanify-ablate/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    return [row["row"] for row in data["rows"]]


def parse_gsm8k_gold(answer_field: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", answer_field)
    return m.group(1).replace(",", "").strip() if m else ""


def load_gsm8k_train(n: int, offset: int = 0) -> list[dict]:
    if n <= 0:
        return []
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"gsm8k_train_{offset}_{n}.json"
    if cache.exists():
        rows = json.loads(cache.read_text())
    else:
        rows = []
        cur = offset
        while len(rows) < n:
            batch = fetch_hf_rows("openai/gsm8k", "main", "train", cur, min(100, n - len(rows)))
            if not batch:
                break
            rows.extend(batch)
            cur += len(batch)
        cache.write_text(json.dumps(rows))
    tasks = []
    for i, r in enumerate(rows[:n]):
        tasks.append({
            "id": f"gsm8k_tr_{offset + i}",
            "verifier": "math",
            "prompt": f"{r['question']}\n\nSolve step by step concisely and end with a single line: #### <number>",
            "gold": parse_gsm8k_gold(r["answer"]),
        })
    return tasks


def load_mmlu_stem_disjoint(n: int, offset_per_cat: int = 100) -> list[dict]:
    """Fetch MMLU-Pro STEM rows starting at offset_per_cat (disjoint from test rows 0..14)."""
    if n <= 0:
        return []
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"mmlu_stem_off{offset_per_cat}_{n}.json"
    if cache.exists():
        rows = json.loads(cache.read_text())
    else:
        per_cat = max(1, (n + len(STEM_CATS) - 1) // len(STEM_CATS))
        buckets = []
        for cat in STEM_CATS:
            got = fetch_hf_rows(
                "TIGER-Lab/MMLU-Pro", "default", "test", offset_per_cat, per_cat, where=f'"category"=\'{cat}\''
            )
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
    letters = "ABCDEFGHIJ"
    tasks = []
    for i, r in enumerate(rows[:n]):
        opts = r["options"]
        opts_str = "\n".join(f"{letters[j]}. {o}" for j, o in enumerate(opts))
        tasks.append({
            "id": f"mmlu_{r.get('category', 'stem').replace(' ', '_')}_{offset_per_cat + i}",
            "verifier": "mcq",
            "prompt": (
                f"Question ({r.get('category', 'stem')}):\n{r['question']}\n\n"
                f"Options:\n{opts_str}\n\n"
                "Think concisely and end with: Final Answer: <LETTER>"
            ),
            "gold": str(r["answer"]).strip().upper(),
            "n_opts": len(opts),
        })
    return tasks


# ---------------------------------------------------------------------------
# Verifiers
# ---------------------------------------------------------------------------
def extract_math_pred(text: str) -> str:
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


def extract_mcq_pred(text: str, n_opts: int) -> str:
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


def extract_code_block(text: str, lang: str) -> str:
    ms = re.findall(rf"```(?:{lang})?\s*\n(.*?)```", text, re.S | re.I)
    if ms:
        return ms[-1].strip()
    return text.strip()


def verify_answer(task: dict, answer_text: str) -> bool:
    v = task["verifier"]
    if v == "math":
        pred = extract_math_pred(answer_text)
        gold = str(task["gold"]).strip()
        try:
            return abs(float(pred) - float(gold)) < 1e-4
        except Exception:
            return pred == gold and pred != ""
    if v == "mcq":
        pred = extract_mcq_pred(answer_text, int(task.get("n_opts", 10)))
        return pred == str(task["gold"]).strip().upper() and pred != ""
    if v == "python":
        code = extract_code_block(answer_text, "python|py")
        if not code:
            return False
        script = code + "\n\n" + task["test"]
        try:
            p = subprocess.run(["python3", "-c", script], capture_output=True, text=True, timeout=8)
            return p.returncode == 0
        except Exception:
            return False
    if v == "c":
        code = extract_code_block(answer_text, "c")
        if not code:
            return False
        src = "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <stdbool.h>\n" + code + "\n" + task["test"]
        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "t.c"
            bin_path = Path(td) / "t"
            c_path.write_text(src)
            try:
                cp = subprocess.run(["gcc", "-O1", "-std=c11", str(c_path), "-o", str(bin_path)], capture_output=True, timeout=10)
                if cp.returncode != 0:
                    return False
                rp = subprocess.run([str(bin_path)], capture_output=True, timeout=5)
                return rp.returncode == 0
            except Exception:
                return False
    return False


# ---------------------------------------------------------------------------
# OpenAI / llama-server client with cached-KV /v1/completions support
# ---------------------------------------------------------------------------
def http_post(url: str, payload: dict, timeout: int = 180) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def split_think_tags(text: str, think_open: str, think_close: str) -> tuple[str, str]:
    if think_close in text:
        pre, post = text.split(think_close, 1)
        if think_open in pre:
            pre = pre.split(think_open, 1)[1]
        return pre.strip(), post.strip()
    return "", text.strip()


def chat_complete(
    api_base: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    think_open: str,
    think_close: str,
    timeout: int = 180,
    system_prompt: str = "",
) -> tuple[str, str, int]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    d = http_post(
        f"{api_base}/v1/chat/completions",
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "cache_prompt": True,
        },
        timeout=timeout,
    )
    msg = (d.get("choices") or [{}])[0].get("message", {})
    content = msg.get("content") or ""
    reas = msg.get("reasoning_content") or ""
    if not reas and think_close in content:
        reas, content = split_think_tags(content, think_open, think_close)
    tok = (d.get("timings") or {}).get("predicted_n") or (d.get("usage") or {}).get("completion_tokens", 0)
    return reas.strip(), content.strip(), int(tok)


def render_prompt_prefix(api_base: str, prompt: str, fallback_template: str | None = None) -> str:
    """Ask llama-server /apply-template for the exact raw prompt prefix (for frozen-KV /v1/completions)."""
    try:
        d = http_post(
            f"{api_base}/apply-template",
            {"messages": [{"role": "user", "content": prompt}], "add_generation_prompt": True},
            timeout=30,
        )
        if isinstance(d, dict) and d.get("prompt"):
            return d["prompt"]
    except Exception:
        pass
    if fallback_template:
        return fallback_template.format(prompt=prompt)
    # Generic ChatML fallback
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def complete_from_pruned_cot(
    api_base: str,
    model: str,
    prompt_prefix: str,
    pruned_cot: str,
    think_open: str,
    think_close: str,
    max_tokens: int,
    timeout: int = 120,
) -> tuple[str, int]:
    """Reuse the frozen prompt KV cache, prefill pruned_cot + think_close, and generate only the final answer."""
    if prompt_prefix.rstrip().endswith(think_open):
        sep = "" if prompt_prefix.endswith("\n") else "\n"
        full_prompt = f"{prompt_prefix}{sep}{pruned_cot}\n{think_close}\n"
    else:
        full_prompt = f"{prompt_prefix}{think_open}\n{pruned_cot}\n{think_close}\n"
    d = http_post(
        f"{api_base}/v1/completions",
        {
            "model": model,
            "prompt": full_prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "cache_prompt": True,
        },
        timeout=timeout,
    )
    text = (d.get("choices") or [{}])[0].get("text") or ""
    # Strip any stray closing tag if model echoed it
    if think_close in text:
        text = text.split(think_close, 1)[-1]
    tok = (d.get("timings") or {}).get("predicted_n") or (d.get("usage") or {}).get("completion_tokens", 0)
    return text.strip(), int(tok)


# ---------------------------------------------------------------------------
# Sentence splitting & CoT Ablation (Delta-Debugging)
# ---------------------------------------------------------------------------
def split_cot_sentences(cot: str) -> list[str]:
    """Split CoT into coherent reasoning sentences/steps while keeping code fences intact."""
    blocks = re.split(r"(```.*?```)", cot, flags=re.S)
    units: list[str] = []
    for blk in blocks:
        if not blk.strip():
            continue
        if blk.startswith("```"):
            units.append(blk.strip())
            continue
        for para in re.split(r"\n+", blk):
            para = para.strip()
            if not para:
                continue
            # Split on sentence-ending punctuation, avoiding single-letter/digit list prefixes like "A. " or "1. "
            sents = re.split(r"(?<![A-Z0-9])(?<=[.!?])\s+(?=[A-Z0-9\-\*\(])", para)
            for s in sents:
                s = s.strip()
                if s:
                    units.append(s)
    return units


def is_filler_sentence(s: str) -> bool:
    return any(p.search(s) for p in FILLER_PATTERNS)


def ablate_cot(
    api_base: str,
    model: str,
    task: dict,
    prompt_prefix: str,
    cot: str,
    orig_answer: str,
    think_open: str,
    think_close: str,
    max_calls: int = 12,
    answer_max_tokens: int = 640,
    min_keep_ratio: float = 0.25,
    min_keep_sents: int = 2,
) -> tuple[str, str, int, int]:
    """Iteratively drop sentences from CoT, keeping only cuts that preserve a verified correct answer."""
    units = split_cot_sentences(cot)
    if len(units) <= min_keep_sents or max_calls <= 0:
        return cot, orig_answer, 0, 0

    calls = 0
    best_units = list(units)
    best_answer = orig_answer
    min_chars = int(len(cot) * min_keep_ratio)
    ans_budget = 896 if task["verifier"] in ("python", "c") else answer_max_tokens

    def allowed(cand_units: list[str]) -> bool:
        return len(cand_units) >= min_keep_sents and len("\n".join(cand_units)) >= min_chars

    def test_candidate(cand_units: list[str]) -> tuple[bool, str]:
        nonlocal calls
        if not allowed(cand_units):
            return False, ""
        calls += 1
        cand_cot = "\n".join(cand_units)
        ans, _ = complete_from_pruned_cot(
            api_base, model, prompt_prefix, cand_cot, think_open, think_close, max_tokens=ans_budget
        )
        return verify_answer(task, ans), ans

    # Pass A: Drop all obvious backtracking/filler sentences in 1 call
    non_filler = [u for u in best_units if not is_filler_sentence(u)]
    if len(non_filler) < len(best_units) and calls < max_calls:
        ok, ans = test_candidate(non_filler)
        if ok:
            best_units = non_filler
            best_answer = ans

    # Pass B: Coarse-to-fine chunk ablation (delta debugging: 1/2 -> 1/4 -> 1/8 chunks)
    for frac in (2, 4, 8):
        if len(best_units) < max(4, frac) or calls >= max_calls:
            break
        chunk_sz = max(2, len(best_units) // frac)
        i = len(best_units)
        while i > 0 and calls < max_calls and len(best_units) > 2:
            lo = max(0, i - chunk_sz)
            cand = best_units[:lo] + best_units[i:]
            if cand:
                ok, ans = test_candidate(cand)
                if ok:
                    best_units = cand
                    best_answer = ans
                    i = lo
                    continue
            i = lo

    # Pass C: Single-sentence greedy ablation (back-to-front, since late verification/loops are most redundant)
    idx = len(best_units) - 1
    while idx >= 0 and calls < max_calls and len(best_units) > 1:
        cand = best_units[:idx] + best_units[idx + 1 :]
        ok, ans = test_candidate(cand)
        if ok:
            best_units = cand
            best_answer = ans
        idx -= 1

    dropped = len(units) - len(best_units)
    return "\n".join(best_units), best_answer, calls, dropped


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Universal Cavemanify Rollout + Sentence-Ablation CoT Pruner")
    ap.add_argument("--api-base", default="http://192.168.1.50:8080", help="OpenAI-compatible server base URL")
    ap.add_argument("--model", default="local", help="Model name for API requests")
    ap.add_argument("--out-dir", required=True, help="Output directory for sft.jsonl, dpo_pairs.jsonl, logs")
    ap.add_argument("--gsm8k", type=int, default=40, help="Number of GSM8K train prompts")
    ap.add_argument("--mmlu", type=int, default=30, help="Number of disjoint MMLU-Pro STEM prompts")
    ap.add_argument("--code", type=int, default=12, help="Number of built-in Python/C coding prompts (max 12)")
    ap.add_argument("--prompts", default="", help="Optional custom JSONL prompts file")
    ap.add_argument("--k", type=int, default=4, help="Max attempts per prompt (1 greedy + k-1 sampled)")
    ap.add_argument("--max-tokens", type=int, default=2048, help="Max rollout tokens per attempt")
    ap.add_argument("--max-ablation-calls", type=int, default=10, help="Max sentence-ablation checks per prompt")
    ap.add_argument("--min-keep-ratio", type=float, default=0.25, help="Min fraction of original CoT chars to preserve")
    ap.add_argument("--min-keep-sents", type=int, default=2, help="Min sentences to keep in pruned CoT")
    ap.add_argument("--terse-rewrite", action="store_true", help="Rewrite pruned CoT into verified caveman-terse telegraphic notes")
    ap.add_argument("--require-terse", action="store_true", help="Only write SFT/DPO rows that pass caveman-terse verification")
    ap.add_argument("--caveman-skill", action="store_true", help="Context distillation: inject JuliusBrussee/caveman skill system prompt during rollout, then strip it from SFT/DPO")
    ap.add_argument("--think-open", default="<think>", help="Opening reasoning tag")
    ap.add_argument("--think-close", default="</think>", help="Closing reasoning tag")
    ap.add_argument("--prompt-template", default="", help="Optional fallback raw template with {prompt}")
    ap.add_argument("--dpo-min-ratio", type=float, default=1.20, help="Min rejected/chosen CoT length ratio for DPO pair")
    ap.add_argument("--resume", action="store_true", help="Skip prompt IDs already in ablation_log.jsonl")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "sft.jsonl"
    dpo_path = out_dir / "dpo_pairs.jsonl"
    log_path = out_dir / "ablation_log.jsonl"

    tasks: list[dict] = []
    tasks.extend(load_gsm8k_train(args.gsm8k))
    tasks.extend(load_mmlu_stem_disjoint(args.mmlu))
    tasks.extend(BUILTIN_CODE_TASKS[: args.code])
    if args.prompts:
        with open(args.prompts, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    tasks.append(json.loads(line))

    done_ids: set[str] = set()
    if args.resume and log_path.exists():
        with log_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["id"])
        print(f"Resuming: {len(done_ids)} prompts already processed.", flush=True)

    print(f"=== Cavemanify Ablate: {len(tasks)} prompts -> {args.api_base} (k={args.k}, max_ablate={args.max_ablation_calls}) ===", flush=True)
    t0 = time.time()
    solved = 0
    total_orig_chars = 0
    total_pruned_chars = 0
    dpo_count = 0

    for idx, task in enumerate(tasks, 1):
        tid = task["id"]
        if tid in done_ids:
            continue
        pt0 = time.time()
        correct_traces: list[tuple[str, str, int]] = []  # (cot, answer, tok)

        # Stage 1: Best-of-k cached-KV rollout
        sys_prompt = CAVEMAN_SKILL_SYSTEM_PROMPT if args.caveman_skill else ""
        for att in range(args.k):
            temp = 0.0 if att == 0 else 0.7
            try:
                cot, ans, tok = chat_complete(
                    args.api_base, args.model, task["prompt"], args.max_tokens, temp,
                    args.think_open, args.think_close, system_prompt=sys_prompt,
                )
            except Exception as e:
                print(f"  [{idx}/{len(tasks)}] {tid} att={att+1} ERR: {e}", flush=True)
                continue
            if verify_answer(task, ans):
                correct_traces.append((cot, ans, tok))
                # Collect at least 2 traces when k>=2 if first was long, or stop early once we have 2 verified traces
                if len(correct_traces) >= 2 or (att == 0 and len(cot) < 250):
                    break

        if not correct_traces:
            rec = {"id": tid, "verifier": task["verifier"], "solved": False, "attempts": args.k, "wall_s": round(time.time() - pt0, 2)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  [{idx:3d}/{len(tasks)}] {tid:22s} | UNSOLVED ({args.k} attempts) | {rec['wall_s']}s", flush=True)
            continue

        solved += 1
        correct_traces.sort(key=lambda x: len(x[0]))
        shortest_cot, shortest_ans, _ = correct_traces[0]
        longest_cot, longest_ans, _ = correct_traces[-1]

        # Stage 2: Sentence-Ablation CoT Pruning with Frozen Prompt KV
        prompt_prefix = render_prompt_prefix(args.api_base, task["prompt"], args.prompt_template or None)
        pruned_cot, pruned_ans, ab_calls, dropped = ablate_cot(
            args.api_base,
            args.model,
            task,
            prompt_prefix,
            shortest_cot,
            shortest_ans,
            args.think_open,
            args.think_close,
            max_calls=args.max_ablation_calls,
            min_keep_ratio=args.min_keep_ratio,
            min_keep_sents=args.min_keep_sents,
        )

        terse_ok = False
        if args.terse_rewrite:
            pruned_cot, pruned_ans, terse_ok = terse_rewrite_cot(
                args.api_base,
                args.model,
                task,
                prompt_prefix,
                pruned_cot,
                pruned_ans,
                args.think_open,
                args.think_close,
            )
            if args.require_terse and not terse_ok:
                rec = {"id": tid, "verifier": task["verifier"], "solved": True, "terse_verified": False, "wall_s": round(time.time() - pt0, 2)}
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"  [{idx:3d}/{len(tasks)}] {tid:22s} | SKIPPED (failed caveman-terse check) | {rec['wall_s']}s", flush=True)
                continue

        orig_c = len(shortest_cot)
        pruned_c = len(pruned_cot)
        total_orig_chars += orig_c
        total_pruned_chars += pruned_c
        red_pct = (1.0 - pruned_c / max(orig_c, 1)) * 100.0

        # Write SFT row (universal format)
        sft_row = {
            "id": tid,
            "verifier": task["verifier"],
            "messages": [
                {"role": "user", "content": task["prompt"]},
                {"role": "assistant", "reasoning_content": pruned_cot, "content": pruned_ans},
            ],
            "orig_cot_chars": orig_c,
            "pruned_cot_chars": pruned_c,
            "terse_verified": terse_ok,
        }
        with sft_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(sft_row, ensure_ascii=False) + "\n")

        # Write DPO pair if meaningful compression achieved
        made_dpo = False
        if len(longest_cot) >= max(pruned_c * args.dpo_min_ratio, pruned_c + 80):
            dpo_row = {
                "id": tid,
                "verifier": task["verifier"],
                "prompt": task["prompt"],
                "chosen_reasoning": pruned_cot,
                "chosen_content": pruned_ans,
                "rejected_reasoning": longest_cot,
                "rejected_content": longest_ans,
            }
            with dpo_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dpo_row, ensure_ascii=False) + "\n")
            dpo_count += 1
            made_dpo = True

        rec = {
            "id": tid,
            "verifier": task["verifier"],
            "solved": True,
            "orig_cot_chars": orig_c,
            "pruned_cot_chars": pruned_c,
            "longest_cot_chars": len(longest_cot),
            "reduction_pct": round(red_pct, 1),
            "dropped_sents": dropped,
            "ablation_calls": ab_calls,
            "made_dpo": made_dpo,
            "wall_s": round(time.time() - pt0, 2),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"  [{idx:3d}/{len(tasks)}] {tid:22s} | CoT {orig_c:4d} -> {pruned_c:4d}c (-{red_pct:4.1f}%, -{dropped} sents, {ab_calls} calls)"
            f"{' +TERSE' if terse_ok else ''}{' +DPO' if made_dpo else ''} | {rec['wall_s']}s",
            flush=True,
        )

    overall_red = (1.0 - total_pruned_chars / max(total_orig_chars, 1)) * 100.0
    summary = {
        "api_base": args.api_base,
        "total_prompts": len(tasks),
        "solved_this_run": solved,
        "dpo_pairs_this_run": dpo_count,
        "total_orig_cot_chars": total_orig_chars,
        "total_pruned_cot_chars": total_pruned_chars,
        "overall_cot_reduction_pct": round(overall_red, 2),
        "wall_s": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== DONE in {summary['wall_s']}s | solved={solved} | DPO pairs={dpo_count} | CoT reduction=-{overall_red:.1f}% ===", flush=True)


if __name__ == "__main__":
    main()
