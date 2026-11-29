"""Benchmark tasks built on top of the official `kaggle-benchmarks` library.

The tasks below follow the same pattern as the examples in
https://github.com/Kaggle/kaggle-benchmarks: each task receives an LLM as its
first argument, prompts it, and records one or more assertions.  The web app
runs these tasks through `Task.run()` and turns the assertion results into the
score matrix shown in the UI.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile

import kaggle_benchmarks as kbench


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n?(.*?)```", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_ALLOWED_AST_NODES = {
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.For,
    ast.If,
    ast.Expr,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Del,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UnaryOp,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.IfExp,
    ast.Call,
    ast.keyword,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.Subscript,
    ast.Slice,
    ast.ListComp,
    ast.GeneratorExp,
    ast.SetComp,
    ast.DictComp,
    ast.comprehension,
    ast.Pass,
    ast.Break,
    ast.Continue,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
}

_FORBIDDEN_AST_NODES = {
    ast.Import,
    ast.ImportFrom,
    ast.Attribute,
    ast.Lambda,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Raise,
    ast.Global,
    ast.Nonlocal,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.Delete,
}

_SAFE_BUILTINS = [
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "filter",
    "float",
    "int",
    "len",
    "list",
    "map",
    "max",
    "min",
    "pow",
    "range",
    "reversed",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
]


def _strip_fences(text: str) -> str:
    match = _FENCE_RE.search(text or "")
    return match.group(1).strip() if match else (text or "").strip()


def _extract_json(text: str) -> dict:
    body = _strip_fences(text)
    match = _JSON_OBJECT_RE.search(body)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}


def _validate_code(code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax error: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, tuple(_FORBIDDEN_AST_NODES)):
            return False, f"forbidden construct: {type(node).__name__}"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return False, "dunder names are not allowed"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, "dunder attributes are not allowed"
    return True, "ok"


def _run_code_tests(code: str, tests: str, timeout: int = 8) -> tuple[bool, str]:
    """Execute model-generated code in an isolated subprocess with tests.

    The code is first checked against a small AST allow-list (no imports, no
    attribute access, no dunder names), then executed with a restricted set of
    builtins.  A hard timeout prevents accidental infinite loops.
    """
    ok, reason = _validate_code(code)
    if not ok:
        return False, reason

    safe = ", ".join(repr(name) for name in _SAFE_BUILTINS)
    script = (
        "import builtins\n"
        f"SAFE = {{name: getattr(builtins, name) for name in [{safe}]}}\n"
        "namespace = {'__builtins__': SAFE}\n"
        f"exec(compile({code!r}, '<model-code>', 'exec'), namespace)\n"
        f"exec(compile({tests!r}, '<tests>', 'exec'), namespace)\n"
    )

    with tempfile.TemporaryDirectory(prefix="kbench-code-") as workdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                cwd=workdir,
                env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"},
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout}s"

    if proc.returncode == 0:
        return True, "all tests passed"
    detail = (proc.stderr or proc.stdout or "").strip()
    return False, detail[-600:] or f"exit code {proc.returncode}"


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


@kbench.task(name="riddle", description="Classic riddle with a keyword check.")
def riddle(llm, riddle: str, answer: str):
    response = llm.prompt(f"{riddle}\nAnswer with a single word.")
    kbench.assertions.assert_contains_regex(
        f"(?i){re.escape(answer)}",
        response,
        expectation=f"Jawaban mengandung '{answer}'.",
    )


@kbench.task(
    name="structured_extraction",
    description="Extract a person's details into strict JSON.",
)
def structured_extraction(llm, bio: str):
    prompt = (
        "Extract the person's name, age, and occupation from the text below.\n"
        'Return ONLY a JSON object with keys "name" (string), "age" (integer), '
        'and "occupation" (string). No markdown, no explanation.\n\n'
        f"Text: {bio}"
    )
    response = llm.prompt(prompt)
    data = _extract_json(response)
    kbench.assertions.assert_equal(
        "Marie Curie", data.get("name"), expectation="Nama harus 'Marie Curie'."
    )
    kbench.assertions.assert_equal(
        66, data.get("age"), expectation="Usia harus 66."
    )
    kbench.assertions.assert_in(
        "physicist",
        str(data.get("occupation", "")).lower(),
        expectation="Pekerjaan harus mengandung 'physicist'.",
    )


@kbench.task(name="math_reasoning", description="Multi-step arithmetic with a strict final answer.")
def math_reasoning(llm, problem: str, answer: float):
    prompt = (
        f"{problem}\n\n"
        "Show your reasoning, then end with a line exactly in this format:\n"
        f"ANSWER: {answer:g}"
    )
    response = llm.prompt(prompt)
    match = re.search(r"ANSWER:\s*(-?\d+(?:\.\d+)?)", response, re.IGNORECASE)
    value = float(match.group(1)) if match else None
    kbench.assertions.assert_true(
        value == float(answer),
        expectation=f"Baris ANSWER harus berisi {answer:g}.",
    )


@kbench.task(name="instruction_following", description="Exact output format with three bullets.")
def instruction_following(llm):
    prompt = (
        "List exactly three benefits of writing unit tests. "
        'Each line must start with "- " and contain one benefit. '
        "Do not add a title, intro, outro, or code fence."
    )
    response = llm.prompt(prompt)
    lines = [line.strip() for line in _strip_fences(response).splitlines() if line.strip()]
    kbench.assertions.assert_equal(
        3, len(lines), expectation="Harus tepat 3 baris."
    )
    kbench.assertions.assert_true(
        all(line.startswith("- ") for line in lines),
        expectation="Setiap baris harus diawali '- '.",
    )


@kbench.task(name="code_fix", description="Fix a Python bug; tests run in a sandbox.")
def code_fix(llm, buggy_code: str, tests: str):
    prompt = (
        "The following Python function should return the sum of the squares of "
        "all numbers in `nums`, but it has a bug. Fix it.\n"
        "Return only the corrected Python code in a single fenced code block, "
        "with no explanation.\n\n"
        f"{buggy_code}"
    )
    response = llm.prompt(prompt)
    code = _strip_fences(response)
    passed, note = _run_code_tests(code, tests)
    kbench.assertions.assert_true(
        passed, expectation=f"Kode harus lulus semua unit test ({note})."
    )


@kbench.task(name="logic", description="Small deductive reasoning puzzle.")
def logic(llm, puzzle: str, answer: str):
    response = llm.prompt(f"{puzzle}\nAnswer with just the name.")
    kbench.assertions.assert_contains_regex(
        f"(?i){re.escape(answer)}",
        response,
        expectation=f"Jawaban harus '{answer}'.",
    )


# ---------------------------------------------------------------------------
# Registry consumed by app.py
# ---------------------------------------------------------------------------

BUGGY_SUM_SQUARES = """def sum_squares(nums):
    total = 0
    for n in nums:
        total += n
    return total
"""

CODE_TESTS = """assert sum_squares([1, 2, 3]) == 14
assert sum_squares([]) == 0
assert sum_squares([-1, 2]) == 5
assert sum_squares([0, 0, 0]) == 0
"""

TASKS = [
    {
        "id": "riddle",
        "name": "Riddle",
        "icon": "🧩",
        "description": "Teka-teki klasik; jawaban harus mengandung kata kunci.",
        "fn": riddle,
        "params": {
            "riddle": "What gets wetter as it dries?",
            "answer": "towel",
        },
        "preview": "What gets wetter as it dries?",
    },
    {
        "id": "structured_extraction",
        "name": "Structured Extraction",
        "icon": "🗂️",
        "description": "Ekstrak nama, usia, dan pekerjaan ke JSON yang valid.",
        "fn": structured_extraction,
        "params": {
            "bio": "Marie Curie was a 66-year-old physicist and chemist.",
        },
        "preview": "Marie Curie was a 66-year-old physicist and chemist.",
    },
    {
        "id": "math_reasoning",
        "name": "Math Reasoning",
        "icon": "🧮",
        "description": "Soal cerita multi-langkah dengan format ANSWER: yang ketat.",
        "fn": math_reasoning,
        "params": {
            "problem": (
                "A train travels 120 km in 1.5 hours. "
                "What is its average speed in km/h?"
            ),
            "answer": 80,
        },
        "preview": "120 km in 1.5 hours — average speed?",
    },
    {
        "id": "instruction_following",
        "name": "Instruction Following",
        "icon": "🎯",
        "description": "Wajib menghasilkan tepat tiga baris bullet, tanpa teks lain.",
        "fn": instruction_following,
        "params": {},
        "preview": "Exactly three '- ' bullets. Nothing else.",
    },
    {
        "id": "code_fix",
        "name": "Code Fix",
        "icon": "🐍",
        "description": "Perbaiki bug Python; kode diuji di sandbox dengan timeout.",
        "fn": code_fix,
        "params": {
            "buggy_code": BUGGY_SUM_SQUARES,
            "tests": CODE_TESTS,
        },
        "preview": "sum_squares([1,2,3]) harus menghasilkan 14.",
    },
    {
        "id": "logic",
        "name": "Logic Puzzle",
        "icon": "🧠",
        "description": "Deduksi sederhana tentang urutan tinggi badan.",
        "fn": logic,
        "params": {
            "puzzle": (
                "Alice is taller than Bob. Carol is shorter than Bob. "
                "Who is the tallest?"
            ),
            "answer": "Alice",
        },
        "preview": "Alice > Bob > Carol. Siapa yang tertinggi?",
    },
]

TASKS_BY_ID = {task["id"]: task for task in TASKS}
