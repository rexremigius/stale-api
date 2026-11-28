"""Pull the Python program out of a raw model completion."""

from __future__ import annotations

import ast
import re

_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)(?:```|\Z)", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>|<thought>.*?</thought>", re.DOTALL | re.IGNORECASE)
_PY_TAGS = {"", "python", "py", "python3", "py3"}


def _defined_names(code: str) -> set[str] | None:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
    return names


def _is_import_only(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    return bool(tree.body) and all(isinstance(n, (ast.Import, ast.ImportFrom)) for n in tree.body)


def extract_code(completion: str | None, required_names: list[str] | None = None) -> tuple[str | None, str]:
    """Return (code, method). `code` is None when nothing usable was found.

    Strategy:
      1. Drop any <think>...</think> block.
      2. Fenced blocks tagged python (or untagged): if one block defines every
         name the test imports, use it, plus any import-only blocks before it.
         Otherwise join all the Python blocks in order.
      3. With no fences: use the whole text if it parses, else the longest
         run of lines from the first `import`/`from`/`def`/`class` line that parses.
    """
    if not completion or not completion.strip():
        return None, "empty"
    text = _THINK.sub("", completion)
    required = [n for n in (required_names or []) if n != "*module*"]

    blocks = [(m.group(1).lower(), m.group(2)) for m in _FENCE.finditer(text)]
    py_blocks = [b for tag, b in blocks if tag in _PY_TAGS and b.strip()]
    if py_blocks:
        if required:
            for i, b in enumerate(py_blocks):
                names = _defined_names(b)
                if names is not None and all(r in names for r in required):
                    prefix = [x for x in py_blocks[:i] if _is_import_only(x)]
                    code = "\n\n".join(prefix + [b]).strip() + "\n"
                    return code, "fenced_match" if not prefix else "fenced_match+imports"
        if len(py_blocks) == 1:
            return py_blocks[0].strip() + "\n", "fenced_single"
        return "\n\n".join(b.strip() for b in py_blocks) + "\n", "fenced_joined"

    stripped = text.strip()
    try:
        ast.parse(stripped)
        return stripped + "\n", "raw"
    except (SyntaxError, ValueError):
        pass
    lines = stripped.splitlines()
    starts = [i for i, ln in enumerate(lines) if re.match(r"\s*(import |from \w|def |class |@)", ln)]
    for s in starts[:3]:
        for e in range(len(lines), s, -1):
            chunk = "\n".join(lines[s:e])
            try:
                ast.parse(chunk)
                return chunk.strip() + "\n", "raw_trimmed"
            except (SyntaxError, ValueError):
                continue
    # Nothing parses; hand back the raw text so the sandbox reports a syntax error.
    return stripped + "\n", "raw_unparsed"
