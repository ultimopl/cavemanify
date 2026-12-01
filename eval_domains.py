#!/usr/bin/env python3
"""
16-problem, 4-domain objective eval suite for testing Caveman thinking compression:
  - math  (4 multi-step algebra / number theory / combinatorics problems)
  - code  (4 algorithmic Python problems graded by executing real unit tests)
  - logic (4 multi-constraint deduction & state-tracking puzzles)
  - agent (4 structured JSON tool-call planning tasks)

Usage:
  python3 eval_domains.py --port 8099 --out results_a1.0.json
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

TASKS = [
    # ---- MATH (multi-step, exact integer answer) ----
    {
        "id": "math_1", "domain": "math",
        "prompt": "Find the sum of all positive integers n <= 200 such that n is divisible by 3 or 5, but NOT divisible by 15. End your final answer with `FINAL: <integer>`.",
        "check": "int", "answer": 8003,
    },
    {
        "id": "math_2", "domain": "math",
        "prompt": "Let a_1 = 2, a_2 = 5, and a_n = 3*a_{n-1} - 2*a_{n-2} for n >= 3. Find a_10. End your final answer with `FINAL: <integer>`.",
        "check": "int", "answer": 1535,  # a_n = 3*2^(n-1) - 1 -> 3*512 - 1 = 1535
    },
    {
        "id": "math_3", "domain": "math",
        "prompt": "Find the remainder when 7^2026 + 3^2026 is divided by 100. End your final answer with `FINAL: <integer>`.",
        "check": "int", "answer": 78,  # (49 + 29) mod 100 = 78
    },
    {
        "id": "math_4", "domain": "math",
        "prompt": "How many 5-digit positive integers have strictly increasing digits from left to right (e.g. 12479) and are divisible by 5? End your final answer with `FINAL: <integer>`.",
        "check": "int", "answer": 1,  # last digit must be 5 (0 can't be > previous), first 4 digits from {1,2,3,4} -> C(4,4)=1 (12345)!
    },
    # ---- CODE (executed against real unit tests) ----
    {
        "id": "code_1", "domain": "code",
        "prompt": "Write a Python function `merge_intervals(intervals)` that takes a list of [start, end] integer intervals, merges overlapping or touching (e.g. [1,3] and [3,5]) intervals, and returns a sorted list of merged [start, end] lists. Output ONLY a ```python``` code block.",
        "check": "py",
        "tests": """
assert merge_intervals([]) == []
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]
""",
    },
    {
        "id": "code_2", "domain": "code",
        "prompt": "Write a Python function `eval_rpn(tokens)` that evaluates a Reverse Polish Notation expression given as a list of strings supporting +, -, *, / (integer division truncating toward zero, like C/Python int(a/b)). Output ONLY a ```python``` code block.",
        "check": "py",
        "tests": """
assert eval_rpn(["2","1","+","3","*"]) == 9
assert eval_rpn(["4","13","5","/","+"]) == 6
assert eval_rpn(["10","6","9","3","+","-11","*","/","*","17","+","5","+"]) == 22
assert eval_rpn(["-7","2","/"]) == -3
""",
    },
    {
        "id": "code_3", "domain": "code",
        "prompt": "Write a Python function `longest_subarray_k(nums, k)` returning the length of the longest contiguous subarray of integers (may contain negatives and zeros) whose sum equals k. Must run in O(n) time. Output ONLY a ```python``` code block.",
        "check": "py",
        "tests": """
assert longest_subarray_k([1,-1,5,-2,3], 3) == 4
assert longest_subarray_k([-2,-1,2,1], 1) == 2
assert longest_subarray_k([0,0,0], 0) == 3
assert longest_subarray_k([1,2,3], 10) == 0
""",
    },
    {
        "id": "code_4", "domain": "code",
        "prompt": "Write a Python function `min_coins(coins, amount)` returning the minimum number of coins needed to make `amount` (or -1 if impossible). Coins can be used unlimited times. Output ONLY a ```python``` code block.",
        "check": "py",
        "tests": """
assert min_coins([1,2,5], 11) == 3
assert min_coins([2], 3) == -1
assert min_coins([1], 0) == 0
assert min_coins([1,3,4], 6) == 2
""",
    },
    # ---- LOGIC (multi-constraint deduction & state tracking) ----
    {
        "id": "logic_1", "domain": "logic",
        "prompt": "Five houses in a row (1 to 5 left-to-right) are owned by Alice, Bob, Carol, Dave, Eve. Clues: (1) Alice is in house 2. (2) Bob is immediately to the right of Carol. (3) Dave is not in house 1 or 5. (4) Eve is to the left of Alice. Who lives in house 5? End with `FINAL: <Name>`.",
        "check": "str", "answer": "bob",  # Eve=1, Alice=2, Dave=3, Carol=4, Bob=5
    },
    {
        "id": "logic_2", "domain": "logic",
        "prompt": "A robot starts at (0,0) facing North. Commands: F=move 1 forward, L=turn left 90 deg, R=turn right 90 deg. Execute: F, F, R, F, F, F, R, F, L, F, F. What is the Manhattan distance |x|+|y| from (0,0)? End with `FINAL: <integer>`.",
        "check": "int", "answer": 6,  # (0,2)N -> (3,2)E -> (3,1)S -> (5,1)E -> |5|+|1|=6
    },
    {
        "id": "logic_3", "domain": "logic",
        "prompt": "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed'. ALL three labels are WRONG. You draw one fruit from the box labeled 'Mixed' and it is an Apple. What is actually inside the box labeled 'Oranges'? Answer with one word: Apples, Oranges, or Mixed. End with `FINAL: <word>`.",
        "check": "str", "answer": "mixed",
    },
    {
        "id": "logic_4", "domain": "logic",
        "prompt": "A clock loses 4 minutes every real hour. It is set to the exact time at 08:00. When the clock displays 12:40 on the same day, how many real minutes have elapsed since 08:00? End with `FINAL: <integer>`.",
        "check": "int", "answer": 300,  # 280 clock mins = (56/60)*real -> real = 280*60/56 = 300
    },
    # ---- AGENT (structured JSON tool calls) ----
    {
        "id": "agent_1", "domain": "agent",
        "prompt": "Tools: search(query), read_file(path), write_file(path, content), run(cmd). A bug in `src/auth.py` causes expired tokens to pass validation. Output ONLY a JSON array of tool calls `[{\"tool\":..., \"args\":...}]` to locate, inspect, fix, and test it.",
        "check": "agent", "need_tools": {"read_file", "write_file", "run"},
    },
    {
        "id": "agent_2", "domain": "agent",
        "prompt": "Tools: list_dir(path), read_file(path), delete_file(path). Clean up all `.tmp` files in `/var/app/cache` after listing the directory. Output ONLY a JSON array of tool calls `[{\"tool\":..., \"args\":...}]`.",
        "check": "agent", "need_tools": {"list_dir", "delete_file"},
    },
    {
        "id": "agent_3", "domain": "agent",
        "prompt": "Tools: query_db(sql), send_email(to, subject, body). Check the `orders` table for failed payments today and email `ops@example.com` with a summary. Output ONLY a JSON array of tool calls `[{\"tool\":..., \"args\":...}]`.",
        "check": "agent", "need_tools": {"query_db", "send_email"},
    },
    {
        "id": "agent_4", "domain": "agent",
        "prompt": "Tools: git_status(), git_diff(path), run(cmd), git_commit(message). Verify tests pass on `app.py` after checking git status and diff, then commit. Output ONLY a JSON array of tool calls `[{\"tool\":..., \"args\":...}]`.",
        "check": "agent", "need_tools": {"git_status", "run", "git_commit"},
    },
]


def ask(port: str, prompt: str):
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4096,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        body, {"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    return d, time.time() - t0


def grade(task, text: str, tool_calls=None) -> bool:
    chk = task["check"]
    if chk == "int":
        m = re.findall(r"FINAL:\s*(-?\d+)", text, re.I)
        if not m:
            m = re.findall(r"-?\d+", text)
        return bool(m) and int(m[-1]) == task["answer"]
    if chk == "str":
        m = re.findall(r"FINAL:\s*([A-Za-z]+)", text, re.I)
        if not m:
            return task["answer"].lower() in text.lower().split()[-5:]
        return m[-1].strip().lower() == task["answer"].lower()
    if chk == "py":
        m = re.findall(r"```(?:python)?\s*(.*?)```", text, re.S | re.I)
        code = m[-1] if m else text
        script = code + "\n" + task["tests"]
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(script)
            p = tf.name
        try:
            res = subprocess.run([sys.executable, p], capture_output=True, timeout=5)
            return res.returncode == 0
        except Exception:
            return False
        finally:
            Path(p).unlink(missing_ok=True)
    if chk == "agent":
        # 1) Native OpenAI / llama.cpp structured tool_calls
        if tool_calls:
            used = set()
            for tc in tool_calls:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    args_raw = fn.get("arguments", "{}")
                    if isinstance(args_raw, str):
                        try:
                            json.loads(args_raw)
                        except Exception:
                            continue
                    used.add(fn["name"])
            if task["need_tools"].issubset(used):
                return True
        # 2) Plain-text JSON array fallback in message.content
        m = re.findall(r"\[.*\]", text, re.S)
        for cand in reversed(m):
            try:
                arr = json.loads(cand)
                if isinstance(arr, list) and arr and all(isinstance(x, dict) and ("tool" in x or "name" in x) for x in arr):
                    used = {x.get("tool") or x.get("name") for x in arr}
                    if task["need_tools"].issubset(used):
                        return True
            except Exception:
                pass
        return False
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="8099")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    # Warmup
    ask(args.port, "Say hi.")

    results = []
    for t in TASKS:
        d, wall = ask(args.port, t["prompt"])
        msg = (d.get("choices") or [{}])[0].get("message", {})
        tim = d.get("timings", {})
        ans = msg.get("content") or ""
        reas = msg.get("reasoning_content") or ""
        tcs = msg.get("tool_calls") or []
        ok = grade(t, ans, tool_calls=tcs)
        row = {
            "id": t["id"], "domain": t["domain"], "pass": ok,
            "wall_s": round(wall, 1),
            "n_tool_calls": len(tcs),
            "gen_tok": tim.get("predicted_n", 0),
            "tg_tps": round(tim.get("predicted_per_second", 0), 1),
            "reason_chars": len(reas),
            "ans_chars": len(ans),
            "finish": (d.get("choices") or [{}])[0].get("finish_reason"),
        }
        results.append(row)
        print(f"{row['id']:8s} pass={str(ok):5s} wall={row['wall_s']:5.1f}s tok={row['gen_tok']:4d} reas_c={row['reason_chars']:5d} ans_c={row['ans_chars']:4d} tg={row['tg_tps']:4.1f}", flush=True)

    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
