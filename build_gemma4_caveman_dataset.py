#!/usr/bin/env python3
"""Build a large (~1,200-sample), balanced, curriculum-ordered Caveman coding dataset
for Gemma 4 26B-A4B Attention-Only LoRA training.

Sources (all real, working open-source code):
  1. raysan5/raylib official examples/ (1★ -> 4★ difficulty, ~210 Raylib 5.x C examples)
  2. TheAlgorithms/C (~350 standalone C algorithms & data structures)
  3. TheAlgorithms/Python (~600 standalone Python algorithms & data structures)
  4. Hand-verified general C / Python / HTML5 Canvas Caveman examples

Outputs structured JSONL ({id, lang, category, difficulty, prompt, think, answer})
so the trainer can render each example using the model's exact native chat template.
"""
import argparse
import ast
import json
import random
import re
from pathlib import Path

from build_raylib_caveman_dataset import (
    strip_header_and_extract_title,
    make_caveman_plan,
    GENERAL_CAVEMAN_EXAMPLES,
)


def clean_c_code(raw: str) -> tuple[str, str]:
    """Extract brief description from Doxygen/top comment and strip noisy license banners."""
    desc = ""
    m = re.search(r"@brief\s+(.+)", raw)
    if m:
        desc = m.group(1).strip()
    else:
        m2 = re.search(r"@file\s+\S+\s*\n\s*\*\s*(.+)", raw)
        if m2:
            desc = m2.group(1).strip()
    # Strip leading /* ... */ block if > 5 lines (license/doxygen header)
    code = re.sub(r"^\s*/\*.*?\*/\s*", "", raw, count=1, flags=re.DOTALL)
    code = re.sub(r"\n{3,}", "\n\n", code).strip()
    return desc, code


def make_c_caveman_think(category: str, name: str, desc: str, code: str) -> str:
    includes = re.findall(r'#include\s+[<"]([^>"]+)[>"]', code)[:5]
    structs = re.findall(r"(?:typedef\s+)?struct\s+(\w+)", code)[:4]
    funcs = re.findall(
        r"^(?:static\s+)?[A-Za-z_][\w\s\*]+?\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*\{",
        code,
        re.MULTILINE,
    )
    funcs = [f for f in funcs if f not in ("main", "if", "for", "while", "switch", "test")][:6]
    parts = [f"Task: C ({category}) — {desc or name}."]
    if includes:
        parts.append(f"Headers: {', '.join(includes)}.")
    if structs:
        parts.append(f"Types: {', '.join(dict.fromkeys(structs))}.")
    if funcs:
        parts.append(f"Functions: {', '.join(dict.fromkeys(funcs))}.")
    parts.append("Handle edge cases, avoid leaks/UB, emit clean compiling C.")
    return "\n".join(parts)


def make_py_caveman_think(category: str, name: str, doc: str, tree: ast.Module) -> str:
    imports = []
    funcs = []
    classes = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
        elif isinstance(node, ast.FunctionDef):
            if not node.name.startswith("test"):
                funcs.append(node.name)
        elif isinstance(node, ast.ClassDef):
            classes.append(node.name)
    parts = [f"Task: Python ({category}) — {doc or name}."]
    if imports:
        parts.append(f"Imports: {', '.join(dict.fromkeys(imports[:5]))}.")
    if classes:
        parts.append(f"Classes: {', '.join(classes[:4])}.")
    if funcs:
        parts.append(f"Functions: {', '.join(funcs[:6])}.")
    parts.append("Keep idiomatic, typed, O-optimal. Emit clean Python.")
    return "\n".join(parts)


def collect_raylib(ex_dir: Path, max_chars: int) -> list[dict]:
    list_path = ex_dir / "examples_list.txt"
    out = []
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
        if len(code) < 120 or len(code) > max_chars:
            continue
        think = make_caveman_plan(category, title, stars, code)
        prompt = (
            f"Write a complete, compilable Raylib C program ({category}): {title}. "
            f"Use modern Raylib 5.x C API. Output only the C code."
        )
        out.append({
            "id": f"raylib/{category}/{name}",
            "lang": "raylib_c",
            "category": category,
            "difficulty": stars,
            "prompt": prompt,
            "think": think,
            "answer": f"```c\n{code}\n```",
        })
    return out


def collect_c_algos(c_dir: Path, max_chars: int, limit: int) -> list[dict]:
    out = []
    for path in sorted(c_dir.rglob("*.c")):
        rel = path.relative_to(c_dir)
        if any(p.startswith(".") or p in ("build", "cmake", "tests") for p in rel.parts):
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        desc, code = clean_c_code(raw)
        if len(code) < 250 or len(code) > max_chars:
            continue
        if "#include" not in code:
            continue
        category = rel.parts[0] if len(rel.parts) > 1 else "misc"
        name = path.stem.replace("_", " ")
        # Rough difficulty 1..4 by code length
        diff = 1 if len(code) < 1200 else (2 if len(code) < 2600 else (3 if len(code) < 4800 else 4))
        prompt = (
            f"Write a complete, clean C implementation of {name} ({category.replace('_', ' ')})"
            + (f": {desc}" if desc else "")
            + ". Output only the C code."
        )
        think = make_c_caveman_think(category, name, desc, code)
        out.append({
            "id": f"c_algo/{rel.as_posix()}",
            "lang": "c",
            "category": category,
            "difficulty": diff,
            "prompt": prompt,
            "think": think,
            "answer": f"```c\n{code}\n```",
        })
    random.Random(42).shuffle(out)
    return out[:limit]


def collect_py_algos(py_dir: Path, max_chars: int, limit: int) -> list[dict]:
    out = []
    skip_dirs = {".git", ".github", "scripts", "docs", "project_euler", "web_programming"}
    for path in sorted(py_dir.rglob("*.py")):
        rel = path.relative_to(py_dir)
        if path.name.startswith("__") or any(p in skip_dirs or p.startswith(".") for p in rel.parts):
            continue
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
        if len(raw) < 250 or len(raw) > max_chars:
            continue
        try:
            tree = ast.parse(raw)
        except SyntaxError:
            continue
        # Must define at least one function or class
        if not any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in tree.body):
            continue
        doc = (ast.get_docstring(tree) or "").splitlines()[0].strip() if ast.get_docstring(tree) else ""
        if len(doc) > 140:
            doc = doc[:137] + "..."
        category = rel.parts[0] if len(rel.parts) > 1 else "misc"
        name = path.stem.replace("_", " ")
        diff = 1 if len(raw) < 1000 else (2 if len(raw) < 2200 else (3 if len(raw) < 4200 else 4))
        prompt = (
            f"Write a clean, idiomatic Python implementation of {name} ({category.replace('_', ' ')})"
            + (f": {doc}" if doc else "")
            + ". Output only the Python code."
        )
        think = make_py_caveman_think(category, name, doc, tree)
        out.append({
            "id": f"py_algo/{rel.as_posix()}",
            "lang": "python",
            "category": category,
            "difficulty": diff,
            "prompt": prompt,
            "think": think,
            "answer": f"```python\n{raw}\n```",
        })
    random.Random(42).shuffle(out)
    return out[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raylib-dir", default="/tmp/raylib-examples/examples")
    ap.add_argument("--c-dir", default="/tmp/the-algorithms-c")
    ap.add_argument("--py-dir", default="/tmp/the-algorithms-py")
    ap.add_argument("--c-limit", type=int, default=350)
    ap.add_argument("--py-limit", type=int, default=550)
    ap.add_argument("--max-chars", type=int, default=6500)
    ap.add_argument("--out", default="/home/lucas/projetos/IA/bc-250/cavemanify/data/gemma4_caveman_coding.jsonl")
    args = ap.parse_args()

    raylib = collect_raylib(Path(args.raylib_dir), args.max_chars)
    c_algos = collect_c_algos(Path(args.c_dir), args.max_chars, args.c_limit)
    py_algos = collect_py_algos(Path(args.py_dir), args.max_chars, args.py_limit)

    general = []
    for rep in range(3):
        for idx, g in enumerate(GENERAL_CAVEMAN_EXAMPLES):
            general.append({
                "id": f"general/{g['category']}_{idx}_r{rep}",
                "lang": g["category"],
                "category": g["category"],
                "difficulty": g["difficulty"],
                "prompt": g["prompt"],
                "think": g["think"],
                "answer": g["answer"],
            })

    records = raylib + c_algos + py_algos + general
    # Curriculum order: 1★ -> 2★ -> 3★ -> 4★, interleaved across languages within each tier
    rng = random.Random(42)
    rng.shuffle(records)
    records.sort(key=lambda r: r["difficulty"])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_lang = {}
    by_diff = {}
    for r in records:
        by_lang[r["lang"]] = by_lang.get(r["lang"], 0) + 1
        by_diff[r["difficulty"]] = by_diff.get(r["difficulty"], 0) + 1
    avg_think = sum(len(r["think"]) for r in records) / len(records)
    avg_ans = sum(len(r["answer"]) for r in records) / len(records)
    print(f"Wrote {len(records)} samples -> {out_path}")
    print(f"By lang: {sorted(by_lang.items())}")
    print(f"By difficulty (1..4): {sorted(by_diff.items())}")
    print(f"Avg think chars: {avg_think:.0f}, Avg answer chars: {avg_ans:.0f}")


if __name__ == "__main__":
    main()
