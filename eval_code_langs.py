#!/usr/bin/env python3
"""
12-task coding benchmark across C, Raylib C, and Python.
Every task is objectively graded by compiling (gcc -O2 -Wall -Wextra -std=c11)
and/or executing real unit tests.

Usage:
  python3 eval_code_langs.py --port 8099 --out code_a2.5.json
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
    # ==================== PURE C (4 tasks) ====================
    {
        "id": "c_ringbuf", "lang": "c",
        "prompt": (
            "Write C11 code (NO main function) implementing a fixed-capacity byte ring buffer:\n"
            "typedef struct { uint8_t *buf; size_t cap, head, tail, count; } RingBuf;\n"
            "void rb_init(RingBuf *rb, uint8_t *storage, size_t cap);\n"
            "int rb_push(RingBuf *rb, uint8_t v); // returns 1 on success, 0 if full\n"
            "int rb_pop(RingBuf *rb, uint8_t *out); // returns 1 on success, 0 if empty\n"
            "size_t rb_count(const RingBuf *rb);\n"
            "Include <stdint.h> and <stddef.h>. Output ONLY a ```c``` code block."
        ),
        "harness": r"""
#include <assert.h>
#include <stdio.h>
int main(void) {
    uint8_t mem[3];
    RingBuf rb;
    rb_init(&rb, mem, 3);
    assert(rb_count(&rb) == 0);
    uint8_t x = 0;
    assert(rb_pop(&rb, &x) == 0);
    assert(rb_push(&rb, 10) == 1);
    assert(rb_push(&rb, 20) == 1);
    assert(rb_push(&rb, 30) == 1);
    assert(rb_push(&rb, 40) == 0);
    assert(rb_count(&rb) == 3);
    assert(rb_pop(&rb, &x) == 1 && x == 10);
    assert(rb_push(&rb, 40) == 1);
    assert(rb_pop(&rb, &x) == 1 && x == 20);
    assert(rb_pop(&rb, &x) == 1 && x == 30);
    assert(rb_pop(&rb, &x) == 1 && x == 40);
    assert(rb_pop(&rb, &x) == 0);
    assert(rb_count(&rb) == 0);
    return 0;
}
""",
    },
    {
        "id": "c_arena", "lang": "c",
        "prompt": (
            "Write C11 code (NO main function) implementing a linear bump-pointer memory arena:\n"
            "typedef struct { uint8_t *base; size_t cap; size_t offset; } Arena;\n"
            "void arena_init(Arena *a, void *mem, size_t cap);\n"
            "void *arena_alloc(Arena *a, size_t size); // 8-byte aligned, returns NULL if insufficient space\n"
            "void arena_reset(Arena *a);\n"
            "Include <stdint.h> and <stddef.h>. Output ONLY a ```c``` code block."
        ),
        "harness": r"""
#include <assert.h>
int main(void) {
    _Alignas(8) uint8_t buf[64];
    Arena a;
    arena_init(&a, buf, sizeof(buf));
    void *p1 = arena_alloc(&a, 3);
    void *p2 = arena_alloc(&a, 10);
    assert(p1 != NULL && p2 != NULL);
    assert(((uintptr_t)p1 % 8) == 0);
    assert(((uintptr_t)p2 % 8) == 0);
    assert((uint8_t*)p2 >= (uint8_t*)p1 + 8);
    assert(arena_alloc(&a, 60) == NULL);
    arena_reset(&a);
    void *p3 = arena_alloc(&a, 64);
    assert(p3 == buf);
    return 0;
}
""",
    },
    {
        "id": "c_csv", "lang": "c",
        "prompt": (
            "Write C11 code (NO main function) implementing:\n"
            "int parse_csv_line(const char *line, char out[][64], int max_fields);\n"
            "Parse one CSV line into `out` (each field null-terminated, max 63 chars), returning number of fields. "
            "Must handle commas inside double quotes, escaped quotes (\"\" -> \"), empty fields (e.g. a,,b -> 3 fields), "
            "and strip trailing \\r or \\n. Include needed standard headers. Output ONLY a ```c``` code block."
        ),
        "harness": r"""
#include <assert.h>
#include <string.h>
int main(void) {
    char f[8][64];
    int n = parse_csv_line("a,\"b,c\",\"d\"\"e\",,end\r\n", f, 8);
    assert(n == 5);
    assert(strcmp(f[0], "a") == 0);
    assert(strcmp(f[1], "b,c") == 0);
    assert(strcmp(f[2], "d\"e") == 0);
    assert(strcmp(f[3], "") == 0);
    assert(strcmp(f[4], "end") == 0);
    return 0;
}
""",
    },
    {
        "id": "c_bfs", "lang": "c",
        "prompt": (
            "Write C11 code (NO main function) implementing 4-directional shortest path on a grid:\n"
            "int grid_shortest_path(int rows, int cols, const char *grid, int sr, int sc, int tr, int tc);\n"
            "`grid` is a flat char array of size rows*cols where '#' is a wall and '.' is walkable. "
            "Return minimum steps from (sr,sc) to (tr,tc), or -1 if unreachable or start/target is a wall. "
            "Include needed standard headers. Output ONLY a ```c``` code block."
        ),
        "harness": r"""
#include <assert.h>
int main(void) {
    const char *g =
        "....#"
        ".###."
        ".#..."
        ".....";
    assert(grid_shortest_path(4, 5, g, 0, 0, 3, 4) == 7);
    assert(grid_shortest_path(4, 5, g, 0, 0, 0, 0) == 0);
    const char *g2 =
        ".#."
        ".#."
        ".#.";
    assert(grid_shortest_path(3, 3, g2, 0, 0, 0, 2) == -1);
    return 0;
}
""",
    },
    # ==================== RAYLIB C (4 tasks) ====================
    {
        "id": "rl_iso", "lang": "raylib_exec",
        "prompt": (
            "Write C11 code using `#include \"raylib.h\"` (NO main function) implementing 2:1 dimetric isometric projection:\n"
            "Vector2 iso_to_screen(float tx, float ty, float tile_w, float tile_h, Vector2 origin);\n"
            "Vector2 screen_to_iso(Vector2 screen, float tile_w, float tile_h, Vector2 origin);\n"
            "Formula: screen.x = origin.x + (tx - ty) * (tile_w * 0.5f), screen.y = origin.y + (tx + ty) * (tile_h * 0.5f), "
            "and `screen_to_iso` must be the exact inverse. Output ONLY a ```c``` code block."
        ),
        "harness": r"""
#include <assert.h>
#include <math.h>
int main(void) {
    Vector2 orig = {400.0f, 100.0f};
    Vector2 s = iso_to_screen(3.5f, 1.5f, 64.0f, 32.0f, orig);
    assert(fabsf(s.x - 464.0f) < 1e-3f);
    assert(fabsf(s.y - 180.0f) < 1e-3f);
    Vector2 t = screen_to_iso(s, 64.0f, 32.0f, orig);
    assert(fabsf(t.x - 3.5f) < 1e-3f);
    assert(fabsf(t.y - 1.5f) < 1e-3f);
    return 0;
}
""",
    },
    {
        "id": "rl_aabb", "lang": "raylib_exec",
        "prompt": (
            "Write C11 code using `#include \"raylib.h\"` (NO main function) implementing decoupled X-then-Y AABB sliding collision:\n"
            "Rectangle move_and_slide(Rectangle box, Vector2 delta, const Rectangle *walls, int wall_count);\n"
            "Move `box.x += delta.x` and resolve overlaps against `walls` using `CheckCollisionRecs` (pushing box flush to wall edge), "
            "then move `box.y += delta.y` and resolve overlaps similarly. Return the updated Rectangle. Output ONLY a ```c``` code block."
        ),
        "harness": r"""
#include <assert.h>
#include <math.h>
int main(void) {
    Rectangle wall = {100.0f, 0.0f, 20.0f, 200.0f};
    Rectangle box = {75.0f, 50.0f, 20.0f, 20.0f};
    // Moving (+10, +15): X hits wall at x=100 -> clamped to x=80, Y still slides +15 -> y=65
    Rectangle res = move_and_slide(box, (Vector2){10.0f, 15.0f}, &wall, 1);
    assert(fabsf(res.x - 80.0f) < 1e-3f);
    assert(fabsf(res.y - 65.0f) < 1e-3f);
    return 0;
}
""",
    },
    {
        "id": "rl_cam", "lang": "raylib_compile",
        "prompt": (
            "Write a complete, single-file Raylib C11 program (`int main(void)`) featuring a 2D top-down player square "
            "moved with WASD (frame-rate independent via `GetFrameTime()`), a smooth-following `Camera2D` with mouse wheel zoom "
            "(`GetMouseWheelMove()`), a background tile grid drawn inside `BeginMode2D`/`EndMode2D`, and HUD text showing player coordinates. "
            "Must compile cleanly with `gcc -O2 -Wall -Wextra -std=c11 -lraylib -lm`. Output ONLY a ```c``` code block."
        ),
        "must_contain": ["InitWindow", "BeginMode2D", "EndMode2D", "GetFrameTime", "GetMouseWheelMove", "CloseWindow"],
    },
    {
        "id": "rl_breakout", "lang": "raylib_compile",
        "prompt": (
            "Write a complete, single-file Raylib C11 Breakout game (`int main(void)`) with: paddle controlled by mouse X and arrow keys, "
            "ball bounce physics with angle based on paddle hit offset, `CheckCollisionCircleRec` for paddle and 5 rows of colored bricks, "
            "score and 3 lives HUD, and restart on key R after game over. "
            "Must compile cleanly with `gcc -O2 -Wall -Wextra -std=c11 -lraylib -lm`. Output ONLY a ```c``` code block."
        ),
        "must_contain": ["InitWindow", "CheckCollisionCircleRec", "BeginDrawing", "EndDrawing", "CloseWindow"],
    },
    # ==================== PYTHON (4 tasks) ====================
    {
        "id": "py_lru", "lang": "py",
        "prompt": (
            "Write a Python class `LRUCache(capacity: int)` with O(1) `get(key) -> int` (returns -1 if missing) "
            "and `put(key, value)` evicting the least recently used key when full. Output ONLY a ```python``` code block."
        ),
        "tests": """
c = LRUCache(2)
c.put(1, 1); c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(4, 4)
assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
""",
    },
    {
        "id": "py_topo", "lang": "py",
        "prompt": (
            "Write a Python function `topo_sort(num_nodes: int, edges: list[tuple[int, int]])` that returns a valid "
            "topological ordering of nodes `0..num_nodes-1` as a list of ints for directed edges `(u, v)` (u before v), "
            "or `None` if a cycle exists. Output ONLY a ```python``` code block."
        ),
        "tests": """
edges = [(0,1),(0,2),(1,3),(2,3)]
ord_ = topo_sort(4, edges)
assert ord_ is not None and sorted(ord_) == [0,1,2,3]
pos = {v: i for i, v in enumerate(ord_)}
assert all(pos[u] < pos[v] for u, v in edges)
assert topo_sort(3, [(0,1),(1,2),(2,0)]) is None
""",
    },
    {
        "id": "py_expr", "lang": "py",
        "prompt": (
            "Write a Python function `eval_expr(s: str) -> float` implementing a recursive-descent parser for arithmetic "
            "expressions with +, -, *, /, unary minus, whitespace, and nested parentheses. Do NOT use `eval`, `exec`, or `ast`. "
            "Output ONLY a ```python``` code block."
        ),
        "tests": """
assert abs(eval_expr("2 + 3 * 4") - 14.0) < 1e-9
assert abs(eval_expr("(2 + 3) * -4") - (-20.0)) < 1e-9
assert abs(eval_expr("10 - 3 - 2") - 5.0) < 1e-9
assert abs(eval_expr("20 / (2 + 3) * 2") - 8.0) < 1e-9
assert abs(eval_expr("--5 + -(2 - 6)") - 9.0) < 1e-9
""",
    },
    {
        "id": "py_sprites", "lang": "py",
        "prompt": (
            "Write a Python function `find_sprites(grid: list[str]) -> list[tuple[int, int, int, int]]` that finds all "
            "4-connected components of '#' characters in a 2D rectangular grid of '.' and '#' and returns a sorted list "
            "of their bounding boxes `(min_r, min_c, max_r, max_c)`. Output ONLY a ```python``` code block."
        ),
        "tests": """
g = [
    ".##..#",
    ".##..#",
    "......",
    "#....#",
    "##....",
]
assert find_sprites(g) == [(0, 1, 1, 2), (0, 5, 1, 5), (3, 0, 4, 1), (3, 5, 3, 5)]
assert find_sprites(["...", "..."]) == []
""",
    },
]


def ask(port: str, prompt_or_msgs, host: str = "127.0.0.1", model: str = "local", timeout: int = 300):
    msgs = [{"role": "user", "content": prompt_or_msgs}] if isinstance(prompt_or_msgs, str) else prompt_or_msgs
    body = json.dumps({
        "model": model,
        "messages": msgs,
        "max_tokens": 4096,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        body, {"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return d, time.time() - t0


def extract_code(text: str) -> str:
    m = re.findall(r"```(?:c|cpp|python|py)?\s*(.*?)```", text, re.S | re.I)
    return m[-1].strip() if m else text.strip()


def grade(task, text: str) -> tuple[bool, str]:
    code = extract_code(text)
    lang = task["lang"]
    if lang == "py":
        if task["id"] == "py_expr" and re.search(r"\b(eval|exec|ast)\b", code):
            return False, "forbidden eval/ast"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(code + "\n" + task["tests"])
            p = Path(tf.name)
        try:
            r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=5)
            return r.returncode == 0, (r.stderr.strip().splitlines()[-1] if r.returncode else "ok")
        except Exception as e:
            return False, str(e)
        finally:
            p.unlink(missing_ok=True)

    # C / Raylib C
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "test.c"
        exe = Path(td) / "test"
        full = code + ("\n" + task["harness"] if "harness" in task else "\n")
        src.write_text(full, encoding="utf-8")
        cmd = ["gcc", "-O2", "-Wall", "-Wextra", "-std=c11", str(src), "-o", str(exe)]
        if lang.startswith("raylib"):
            cmd += ["-lraylib", "-lm"]
        else:
            cmd += ["-lm"]
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if comp.returncode != 0:
            err = (comp.stderr.strip().splitlines()[:2] or ["compile failed"])
            return False, "compile: " + " | ".join(err)
        if lang == "raylib_compile":
            missing = [k for k in task["must_contain"] if k not in code]
            if missing:
                return False, f"missing: {missing}"
            warns = len([l for l in comp.stderr.splitlines() if "warning:" in l])
            return True, f"ok (warnings={warns})"
        # Execute compiled binary
        try:
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=5)
            return run.returncode == 0, (run.stderr.strip().splitlines()[-1] if run.returncode else "ok")
        except Exception as e:
            return False, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", default="8099")
    ap.add_argument("--model", default="local")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--retries", type=int, default=0, help="Compiler/test error feedback retries on failure")
    args = ap.parse_args()

    if args.model != "rightnow-mini-deep":
        ask(args.port, "Say hi.", host=args.host, model=args.model, timeout=args.timeout)
    rows = []
    for t in TASKS:
        msgs = [{"role": "user", "content": t["prompt"]}]
        total_wall = 0.0
        total_tok = 0
        total_reas = 0
        last_tg = 0.0
        ok = False
        note = ""
        ans = ""
        attempts = 0
        deep_meta = None
        for attempt in range(args.retries + 1):
            attempts = attempt + 1
            d, wall = ask(args.port, msgs, host=args.host, model=args.model, timeout=args.timeout)
            if "deep" in d:
                deep_meta = d["deep"]
            msg = (d.get("choices") or [{}])[0].get("message", {})
            tim = d.get("timings", {})
            ans = msg.get("content") or ""
            reas = msg.get("reasoning_content") or ""
            total_wall += wall
            total_tok += tim.get("predicted_n", 0) or (deep_meta.get("completion_tokens_all", 0) if deep_meta else 0)
            total_reas += len(reas)
            last_tg = tim.get("predicted_per_second", 0)
            ok, note = grade(t, ans)
            if ok or attempt >= args.retries:
                break
            prev_code = extract_code(ans)
            if prev_code:
                msgs.append({"role": "assistant", "content": prev_code})
                msgs.append({
                    "role": "user",
                    "content": (
                        f"Your code failed with:\n{note}\n\n"
                        f"Fix the error and output ONLY the complete corrected code."
                    ),
                })
            else:
                msgs.append({
                    "role": "user",
                    "content": (
                        f"You did not output code (ran out of tokens thinking). "
                        f"Keep reasoning brief and output ONLY the complete working code."
                    ),
                })
        row = {
            "id": t["id"],
            "group": "c" if t["lang"] == "c" else ("raylib" if t["lang"].startswith("raylib") else "python"),
            "pass": ok, "note": note, "attempts": attempts,
            "wall_s": round(total_wall, 1),
            "gen_tok": total_tok,
            "tg_tps": round(last_tg, 1),
            "reason_chars": total_reas,
            "ans_chars": len(ans),
        }
        if deep_meta is not None:
            row["deep"] = deep_meta
        rows.append(row)
        print(f"{row['id']:12s} pass={str(ok):5s} att={attempts} wall={row['wall_s']:5.1f}s tok={row['gen_tok']:4d} reas_c={row['reason_chars']:5d} tg={row['tg_tps']:4.1f}  {note}", flush=True)

    args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
