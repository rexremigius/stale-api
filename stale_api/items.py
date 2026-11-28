"""Loading and validating benchmark items."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .paths import SCHEMA_PATH

REQUIRED_FIELDS = ("library", "old_api", "new_api", "task", "doc_snippet", "test", "pinned_version")

# Common import aliases, used to turn "np.float" into "numpy.float".
ALIAS_TO_MODULE = {
    "np": "numpy",
    "pd": "pandas",
    "plt": "matplotlib.pyplot",
    "sa": "sqlalchemy",
    "sk": "sklearn",
    "tf": "tensorflow",
    "sns": "seaborn",
}

_PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(\[[A-Za-z0-9_,.-]+\])?==([A-Za-z0-9.+!_-]+)$")


class ItemError(ValueError):
    """Raised for an item that does not satisfy the schema."""


@dataclass
class Item:
    id: str
    library: str
    old_api: str
    new_api: str
    task: str
    doc_snippet: str
    test: str
    pins: tuple[str, ...]
    old_patterns: list[str]
    new_patterns: list[str]
    patterns_derived: bool
    raw: dict[str, Any] = field(repr=False)
    source: str | None = None

    @property
    def kind(self) -> str:
        return self.raw.get("kind", "real")

    @property
    def cutoff_bucket(self) -> str | None:
        return self.raw.get("cutoff_bucket")

    @property
    def runtime_probes(self) -> list[str]:
        return list(self.raw.get("runtime_probes") or [])

    @property
    def support_files(self) -> dict[str, str]:
        return dict(self.raw.get("support_files") or {})

    @property
    def probe(self) -> dict[str, str] | None:
        return self.raw.get("probe")

    @property
    def timeout_s(self) -> float | None:
        return self.raw.get("timeout_s")

    def required_names(self) -> list[str]:
        """Names the test imports from `solution`."""
        return solution_imports(self.test)


def normalize_pins(pinned_version: str | list[str]) -> tuple[str, ...]:
    """Return sorted, canonical `name==version` pins. Rejects anything but exact pins."""
    if isinstance(pinned_version, str):
        parts = [p for p in re.split(r"[\s,;]+", pinned_version.strip()) if p]
    elif isinstance(pinned_version, list):
        parts = [str(p).strip() for p in pinned_version if str(p).strip()]
    else:
        raise ItemError(f"pinned_version must be a string or list, got {type(pinned_version).__name__}")
    if not parts:
        raise ItemError("pinned_version is empty")
    pins = {}
    for p in parts:
        m = _PIN_RE.match(p)
        if not m:
            raise ItemError(
                f"pinned_version entry {p!r} is not an exact pin. Use 'package==X.Y.Z' "
                "(ranges like >= or ~= are rejected to keep sandboxes reproducible)."
            )
        name = re.sub(r"[-_.]+", "-", m.group(1)).lower()
        extras = m.group(2) or ""
        if name in pins:
            raise ItemError(f"pinned_version lists {name} twice")
        pins[name] = f"{name}{extras}=={m.group(3)}"
    return tuple(sorted(pins.values()))


def solution_imports(test_src: str) -> list[str]:
    try:
        tree = ast.parse(test_src)
    except SyntaxError as e:
        raise ItemError(f"test does not parse: {e}") from e
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "solution":
            names.extend(a.name for a in node.names if a.name != "*")
        elif isinstance(node, ast.Import) and any(a.name == "solution" for a in node.names):
            names.append("*module*")
    return names


def derive_patterns(api: str) -> list[str]:
    """Best-effort guess at AST patterns from a free-text API name.

    "pandas.DataFrame.append" -> [".append()"]   (instance method on a class)
    "DataFrame.append"        -> [".append()"]
    "np.float"                -> ["numpy.float"]
    "pd.concat"               -> ["pandas.concat"]
    "BaseModel.dict()"        -> [".dict()"]
    Explicit `old_api_patterns` / `new_api_patterns` are always better.
    """
    out = []
    for chunk in re.split(r"\s*(?:,|/|\bor\b|\band\b)\s*", api.strip()):
        s = chunk.strip().strip("`").rstrip(";")
        if not s:
            continue
        s = re.sub(r"\(.*\)$", "", s)  # drop any argument list
        segs = [x for x in s.split(".") if x]
        if not segs or not all(re.fullmatch(r"[A-Za-z_]\w*", x) for x in segs):
            continue
        segs[0] = ALIAS_TO_MODULE.get(segs[0], segs[0])
        # A capitalised segment that is not last means "method of a class".
        if len(segs) >= 2 and any(x[:1].isupper() for x in segs[:-1]):
            out.append(f".{segs[-1]}()")
        elif len(segs) == 1:
            out.append(f".{segs[0]}()")
        else:
            out.append(".".join(segs))
    return out


def _validate_schema(raw: dict[str, Any], where: str) -> None:
    try:
        import jsonschema  # type: ignore
    except ImportError:  # pragma: no cover - jsonschema is a declared dependency
        missing = [f for f in REQUIRED_FIELDS if f not in raw]
        if missing:
            raise ItemError(f"{where}: missing required fields {missing}")
        return
    schema = json.loads(SCHEMA_PATH.read_text())
    errors = sorted(jsonschema.Draft202012Validator(schema).iter_errors(raw), key=lambda e: list(e.path))
    if errors:
        msgs = "; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors[:5])
        raise ItemError(f"{where}: {msgs}")


def make_item(raw: dict[str, Any], default_id: str | None = None, source: str | None = None) -> Item:
    where = source or default_id or "<item>"
    _validate_schema(raw, where)
    item_id = raw.get("id") or default_id
    if not item_id:
        raise ItemError(f"{where}: item has no id and none could be derived")
    pins = normalize_pins(raw["pinned_version"])
    names = solution_imports(raw["test"])
    if not names:
        raise ItemError(f"{where}: test must import the model's code with `from solution import ...`")
    for key, code in (("reference_new", raw.get("reference_new")), ("reference_old", raw.get("reference_old"))):
        if code is not None:
            try:
                ast.parse(code)
            except SyntaxError as e:
                raise ItemError(f"{where}: {key} does not parse: {e}") from e
    for rel in (raw.get("support_files") or {}):
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts or rel in ("solution.py", "test_solution.py", "conftest.py"):
            raise ItemError(f"{where}: support file path {rel!r} is not allowed")
    derived = False
    old_p = list(raw.get("old_api_patterns") or [])
    new_p = list(raw.get("new_api_patterns") or [])
    if not old_p:
        old_p, derived = derive_patterns(raw["old_api"]), True
    if not new_p:
        new_p, derived = derive_patterns(raw["new_api"]), True
    from .api_match import parse_pattern  # local import to avoid a cycle

    for p in old_p + new_p:
        parse_pattern(p)  # raises ValueError on a bad pattern
    return Item(
        id=str(item_id),
        library=raw["library"],
        old_api=raw["old_api"],
        new_api=raw["new_api"],
        task=raw["task"],
        doc_snippet=raw["doc_snippet"],
        test=raw["test"],
        pins=pins,
        old_patterns=old_p,
        new_patterns=new_p,
        patterns_derived=derived,
        raw=raw,
        source=source,
    )


def _iter_raw(path: Path) -> Iterable[tuple[dict[str, Any], str | None, str]]:
    if path.suffix == ".jsonl":
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if line.strip():
                yield json.loads(line), None, f"{path}:{i}"
        return
    data = json.loads(path.read_text())
    if isinstance(data, list):
        for i, raw in enumerate(data):
            yield raw, None, f"{path}[{i}]"
    else:
        yield data, path.stem, str(path)


def load_items(paths: Iterable[str | Path]) -> dict[str, Item]:
    """Load items from files and/or directories (recursive *.json / *.jsonl)."""
    files: list[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files.extend(sorted(x for x in p.rglob("*") if x.suffix in (".json", ".jsonl") and x.is_file()))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    items: dict[str, Item] = {}
    for f in files:
        for raw, default_id, where in _iter_raw(f):
            item = make_item(raw, default_id=default_id, source=where)
            if item.id in items:
                raise ItemError(f"duplicate item id {item.id!r} in {where} and {items[item.id].source}")
            items[item.id] = item
    return items
