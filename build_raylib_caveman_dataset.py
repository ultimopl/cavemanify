#!/usr/bin/env python3
"""Build a curriculum-ordered (1★ -> 4★) Caveman Raylib C + general coding SFT dataset
for WebBrain-RingLoop-16B-A1.4B Attention-Only LoRA training.

Reads official raysan5/raylib examples/examples_list.txt and strips boilerplate license
headers while generating crisp, zero-hedging Caveman <think>...</think> plans.
"""
import argparse
import json
import os
import re
from pathlib import Path

RAYLIB_APIS_RE = re.compile(
    r"\b("
    r"InitWindow|CloseWindow|SetTargetFPS|WindowShouldClose|BeginDrawing|EndDrawing|"
    r"ClearBackground|BeginMode2D|EndMode2D|BeginMode3D|EndMode3D|BeginShaderMode|"
    r"EndShaderMode|BeginTextureMode|EndTextureMode|BeginBlendMode|EndBlendMode|"
    r"DrawText|DrawRectangle\w*|DrawCircle\w*|DrawLine\w*|DrawTriangle\w*|DrawPoly\w*|"
    r"DrawTexture\w*|DrawModel\w*|DrawCube\w*|DrawSphere\w*|DrawGrid|DrawMesh|"
    r"LoadTexture\w*|UnloadTexture|LoadModel\w*|UnloadModel|LoadShader\w*|UnloadShader|"
    r"LoadSound|LoadMusicStream|PlaySound|PlayMusicStream|UpdateMusicStream|InitAudioDevice|"
    r"IsKeyDown|IsKeyPressed|IsMouseButtonDown|IsMouseButtonPressed|GetMousePosition|"
    r"GetMouseWheelMove|GetFrameTime|GetScreenWidth|GetScreenHeight|UpdateCamera|"
    r"CheckCollision\w*|GetWorldToScreen|GetScreenToWorld2D|GetMouseRay|GetRayCollision\w*|"
    r"SetConfigFlags|SetShaderValue|LoadRenderTexture|GenMesh\w*|LoadFont\w*"
    r")\b"
)


def strip_header_and_extract_title(src: str, fallback_name: str):
    """Extract example description from Raylib's standard banner comment and strip license."""
    title = fallback_name.replace("_", " ")
    m = re.search(r"raylib\s+\[[^\]]+\]\s+example\s*-\s*(.+)", src)
    if m:
        title = m.group(1).strip()

    # Drop the leading /* ... */ banner comment
    code = re.sub(r"^\s*/\*.*?\*/\s*", "", src, count=1, flags=re.DOTALL)
    # Collapse >2 blank lines
    code = re.sub(r"\n{3,}", "\n\n", code).strip()
    return title, code


def make_caveman_plan(category: str, title: str, stars: int, code: str) -> str:
    """Synthesize a crisp, telegraphic Caveman <think> plan from the actual C source."""
    includes = re.findall(r'#include\s+[<"]([^>"]+)[>"]', code)
    structs = re.findall(r"typedef\s+struct\s+(\w+)?\s*\{[^}]*\}\s*(\w+);", code, re.DOTALL)
    struct_names = [s[1] for s in structs][:6]
    funcs = re.findall(r"^(?:static\s+)?[A-Za-z_][\w\s\*]+?\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*\{", code, re.MULTILINE)
    funcs = [f for f in funcs if f not in ("main", "if", "for", "while", "switch")][:6]
    apis = []
    seen = set()
    for a in RAYLIB_APIS_RE.findall(code):
        if a not in seen:
            seen.add(a)
            apis.append(a)
    apis = apis[:12]

    has_3d = any(x in code for x in ("BeginMode3D", "Camera3D", "DrawCube", "DrawModel"))
    has_2d_cam = "BeginMode2D" in code or "Camera2D" in code
    has_shader = "LoadShader" in code or "BeginShaderMode" in code
    has_audio = "InitAudioDevice" in code

    lines = [
        f"Goal: Raylib C ({category}, {stars}/4) — {title}.",
        f"Headers: {', '.join(includes[:5]) or 'raylib.h'}.",
    ]
    if struct_names:
        lines.append(f"Structs: {', '.join(struct_names)}.")
    if funcs:
        lines.append(f"Helpers: {', '.join(funcs)}.")
    mode = []
    if has_3d:
        mode.append("3D camera/scene")
    if has_2d_cam:
        mode.append("2D camera")
    if has_shader:
        mode.append("custom shader")
    if has_audio:
        mode.append("audio device")
    if mode:
        lines.append(f"Subsystems: {', '.join(mode)}.")
    if apis:
        lines.append(f"Core APIs: {', '.join(apis)}.")
    lines.append("Flow: Init -> loop(input/update, BeginDrawing..EndDrawing) -> unload & CloseWindow. Emit clean C.")
    return "\n".join(lines)


GENERAL_CAVEMAN_EXAMPLES = [
    {
        "difficulty": 1,
        "category": "general_c",
        "prompt": "Write a C function `int binary_search(const int *arr, int n, int target)` that returns the index of `target` in sorted array `arr`, or -1 if not found. Output only C code.",
        "think": "Binary search on sorted int array. lo=0, hi=n-1. mid=lo+(hi-lo)/2 avoids overflow. Compare arr[mid] vs target. Return mid or -1.",
        "answer": "```c\nint binary_search(const int *arr, int n, int target) {\n    int lo = 0, hi = n - 1;\n    while (lo <= hi) {\n        int mid = lo + (hi - lo) / 2;\n        if (arr[mid] == target) return mid;\n        if (arr[mid] < target) lo = mid + 1;\n        else hi = mid - 1;\n    }\n    return -1;\n}\n```",
    },
    {
        "difficulty": 2,
        "category": "general_c",
        "prompt": "Write a complete C program that implements a min-heap of integers with `push` and `pop` and prints sorted output of `{9, 4, 7, 1, 3, 6}`.",
        "think": "Array binary min-heap. Parent=(i-1)/2, children=2i+1, 2i+2. push: append + sift-up. pop: swap root with last, shrink, sift-down. Print popped values.",
        "answer": "```c\n#include <stdio.h>\n\ntypedef struct { int data[64]; int size; } MinHeap;\n\nstatic void swap(int *a, int *b) { int t = *a; *a = *b; *b = t; }\n\nstatic void heap_push(MinHeap *h, int v) {\n    int i = h->size++;\n    h->data[i] = v;\n    while (i > 0) {\n        int p = (i - 1) / 2;\n        if (h->data[p] <= h->data[i]) break;\n        swap(&h->data[p], &h->data[i]);\n        i = p;\n    }\n}\n\nstatic int heap_pop(MinHeap *h) {\n    int top = h->data[0];\n    h->data[0] = h->data[--h->size];\n    int i = 0;\n    while (1) {\n        int l = 2 * i + 1, r = 2 * i + 2, m = i;\n        if (l < h->size && h->data[l] < h->data[m]) m = l;\n        if (r < h->size && h->data[r] < h->data[m]) m = r;\n        if (m == i) break;\n        swap(&h->data[i], &h->data[m]);\n        i = m;\n    }\n    return top;\n}\n\nint main(void) {\n    MinHeap h = {0};\n    int vals[] = {9, 4, 7, 1, 3, 6};\n    for (int i = 0; i < 6; i++) heap_push(&h, vals[i]);\n    while (h.size > 0) printf(\"%d \", heap_pop(&h));\n    printf(\"\\n\");\n    return 0;\n}\n```",
    },
    {
        "difficulty": 2,
        "category": "general_py",
        "prompt": "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges overlapping intervals. Output only Python code.",
        "think": "Sort by start. Walk list: if empty or cur.start > out[-1].end append; else merge end = max(out[-1].end, cur.end). O(n log n).",
        "answer": "```python\ndef merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    if not intervals:\n        return []\n    intervals = sorted(intervals, key=lambda x: x[0])\n    merged = [intervals[0]]\n    for start, end in intervals[1:]:\n        prev_s, prev_e = merged[-1]\n        if start <= prev_e:\n            merged[-1] = (prev_s, max(prev_e, end))\n        else:\n            merged.append((start, end))\n    return merged\n```",
    },
    {
        "difficulty": 3,
        "category": "general_py",
        "prompt": "Write a Python function `dijkstra(graph: dict[str, list[tuple[str, int]]], start: str) -> dict[str, int]` returning shortest distances from `start`. Output only Python code.",
        "think": "Use heapq priority queue (dist, node). dist={start:0}. Pop min; skip stale d>dist[u]. Relax neighbors v with w. Return dist.",
        "answer": "```python\nimport heapq\n\ndef dijkstra(graph: dict[str, list[tuple[str, int]]], start: str) -> dict[str, int]:\n    dist = {start: 0}\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in graph.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n```",
    },
    {
        "difficulty": 3,
        "category": "general_html",
        "prompt": "Write a complete, playable Breakout game as a single HTML file with inline JavaScript and canvas: paddle controlled by mouse and arrow keys, ball physics with angle depending on where it hits the paddle, 5 rows of bricks with different colors and points, score, 3 lives, and a restart on game over. Output only the code.",
        "think": "Single HTML+canvas Breakout. Horizontal paddle at bottom: ArrowLeft/ArrowRight + mousemove clamped to [0, W-pw]. Ball speed constant; paddle hit computes rel=(ball.x-paddleCenter)/(pw/2) -> angle=rel*(PI/3), vx=speed*sin(angle), vy=-speed*cos(angle). 5 brick rows (colors + 50..10 pts). Score, 3 lives, Game Over/Win overlay + click/Space restart.",
        "answer": """```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Breakout</title>
<style>
  body { margin: 0; background: #111; color: #eee; font-family: sans-serif; display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100vh; }
  canvas { background: #181824; border: 2px solid #444; display: block; }
  #hud { margin-bottom: 8px; font-size: 18px; }
</style>
</head>
<body>
<div id="hud">Score: <span id="score">0</span> | Lives: <span id="lives">3</span></div>
<canvas id="c" width="640" height="480"></canvas>
<script>
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
const scoreEl = document.getElementById('score');
const livesEl = document.getElementById('lives');

const ROWS = 5, COLS = 10, BW = 54, BH = 18, PAD = 6, OX = 22, OY = 48;
const ROW_COLORS = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#3498db'];
const ROW_POINTS = [50, 40, 30, 20, 10];
const BALL_SPEED = 5;

let paddle, ball, bricks, score, lives, state, keys = {};

function resetBall() {
  ball = { x: canvas.width / 2, y: canvas.height - 48, r: 7, vx: BALL_SPEED * 0.6, vy: -BALL_SPEED * 0.8 };
}

function init() {
  paddle = { w: 96, h: 12, x: (canvas.width - 96) / 2, y: canvas.height - 26, speed: 7 };
  bricks = [];
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      bricks.push({ x: OX + c * (BW + PAD), y: OY + r * (BH + PAD), w: BW, h: BH, color: ROW_COLORS[r], pts: ROW_POINTS[r], alive: true });
    }
  }
  score = 0;
  lives = 3;
  state = 'play';
  resetBall();
  updateHud();
}

function updateHud() {
  scoreEl.textContent = score;
  livesEl.textContent = lives;
}

window.addEventListener('keydown', e => {
  keys[e.key] = true;
  if (state !== 'play' && (e.key === ' ' || e.key === 'Enter')) init();
});
window.addEventListener('keyup', e => { keys[e.key] = false; });
canvas.addEventListener('mousemove', e => {
  const rect = canvas.getBoundingClientRect();
  paddle.x = Math.max(0, Math.min(canvas.width - paddle.w, e.clientX - rect.left - paddle.w / 2));
});
canvas.addEventListener('click', () => { if (state !== 'play') init(); });

function update() {
  if (state !== 'play') return;
  if (keys['ArrowLeft']) paddle.x = Math.max(0, paddle.x - paddle.speed);
  if (keys['ArrowRight']) paddle.x = Math.min(canvas.width - paddle.w, paddle.x + paddle.speed);

  ball.x += ball.vx;
  ball.y += ball.vy;

  if (ball.x - ball.r < 0) { ball.x = ball.r; ball.vx = -ball.vx; }
  if (ball.x + ball.r > canvas.width) { ball.x = canvas.width - ball.r; ball.vx = -ball.vx; }
  if (ball.y - ball.r < 0) { ball.y = ball.r; ball.vy = -ball.vy; }

  // Paddle bounce with hit-position angle
  if (ball.vy > 0 && ball.y + ball.r >= paddle.y && ball.y - ball.r <= paddle.y + paddle.h &&
      ball.x >= paddle.x && ball.x <= paddle.x + paddle.w) {
    const rel = Math.max(-1, Math.min(1, (ball.x - (paddle.x + paddle.w / 2)) / (paddle.w / 2)));
    const angle = rel * (Math.PI / 3);
    ball.vx = BALL_SPEED * Math.sin(angle);
    ball.vy = -BALL_SPEED * Math.cos(angle);
    ball.y = paddle.y - ball.r;
  }

  // Brick collisions
  let remaining = 0;
  for (const b of bricks) {
    if (!b.alive) continue;
    remaining++;
    if (ball.x + ball.r > b.x && ball.x - ball.r < b.x + b.w &&
        ball.y + ball.r > b.y && ball.y - ball.r < b.y + b.h) {
      b.alive = false;
      remaining--;
      score += b.pts;
      updateHud();
      ball.vy = -ball.vy;
      break;
    }
  }
  if (remaining === 0) state = 'win';

  if (ball.y - ball.r > canvas.height) {
    lives--;
    updateHud();
    if (lives <= 0) state = 'over';
    else resetBall();
  }
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (const b of bricks) {
    if (!b.alive) continue;
    ctx.fillStyle = b.color;
    ctx.fillRect(b.x, b.y, b.w, b.h);
  }
  ctx.fillStyle = '#ecf0f1';
  ctx.fillRect(paddle.x, paddle.y, paddle.w, paddle.h);
  ctx.beginPath();
  ctx.arc(ball.x, ball.y, ball.r, 0, Math.PI * 2);
  ctx.fillStyle = '#fff';
  ctx.fill();

  if (state !== 'play') {
    ctx.fillStyle = 'rgba(0,0,0,0.65)';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#fff';
    ctx.textAlign = 'center';
    ctx.font = '32px sans-serif';
    ctx.fillText(state === 'win' ? 'YOU WIN!' : 'GAME OVER', canvas.width / 2, canvas.height / 2 - 12);
    ctx.font = '16px sans-serif';
    ctx.fillText('Click or press Space to restart', canvas.width / 2, canvas.height / 2 + 22);
  }
}

function loop() { update(); draw(); requestAnimationFrame(loop); }
init();
loop();
</script>
</body>
</html>
```""",
    },
]


def format_ringloop(prompt: str, think: str, answer: str) -> str:
    return (
        f"<role>HUMAN</role>{prompt}"
        f"<role>ASSISTANT</role><think>\n{think}\n</think>\n{answer}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples-dir", default="/tmp/raylib-examples/examples")
    ap.add_argument("--out", default="/home/lucas/projetos/IA/bc-250/cavemanify/data/ringloop_raylib_caveman.jsonl")
    ap.add_argument("--max-chars", type=int, default=14000, help="Skip huge examples that exceed context")
    args = ap.parse_args()

    ex_dir = Path(args.examples_dir)
    list_path = ex_dir / "examples_list.txt"
    records = []
    skipped = 0

    for line in list_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(";")
        if len(parts) < 3:
            continue
        category, name, stars_str = parts[0], parts[1], parts[2]
        stars = stars_str.count("★")
        c_path = ex_dir / category / f"{name}.c"
        if not c_path.exists():
            continue
        raw = c_path.read_text(encoding="utf-8", errors="replace")
        title, code = strip_header_and_extract_title(raw, name)
        if len(code) > args.max_chars:
            skipped += 1
            continue

        think = make_caveman_plan(category, title, stars, code)
        prompt = (
            f"Write a complete, compilable Raylib C program ({category} example): {title}. "
            f"Use modern Raylib 5.x C API. Output only the C code."
        )
        answer = f"```c\n{code}\n```"
        records.append({
            "id": f"raylib/{category}/{name}",
            "category": category,
            "difficulty": stars,
            "prompt": prompt,
            "think": think,
            "answer": answer,
            "text": format_ringloop(prompt, think, answer),
        })

    # Add general Caveman coding examples (duplicated 3x so model stays sharp on non-Raylib too)
    for rep in range(3):
        for idx, g in enumerate(GENERAL_CAVEMAN_EXAMPLES):
            records.append({
                "id": f"general/{g['category']}_{idx}_r{rep}",
                "category": g["category"],
                "difficulty": g["difficulty"],
                "prompt": g["prompt"],
                "think": g["think"],
                "answer": g["answer"],
                "text": format_ringloop(g["prompt"], g["think"], g["answer"]),
            })

    # Curriculum sort: 1★ -> 2★ -> 3★ -> 4★ (easy to difficult!)
    records.sort(key=lambda r: (r["difficulty"], r["category"], r["id"]))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_diff = {}
    for r in records:
        by_diff[r["difficulty"]] = by_diff.get(r["difficulty"], 0) + 1
    avg_think = sum(len(r["think"]) for r in records) / len(records)
    avg_code = sum(len(r["answer"]) for r in records) / len(records)
    print(f"Wrote {len(records)} curriculum samples (skipped {skipped} >{args.max_chars} chars) -> {out_path}")
    print(f"Difficulty breakdown (1★..4★): {sorted(by_diff.items())}")
    print(f"Avg think chars: {avg_think:.0f}, Avg answer chars: {avg_code:.0f}")


if __name__ == "__main__":
    main()
