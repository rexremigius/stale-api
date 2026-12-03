"""Static detection of old/new API use with Python's `ast` module.

Pattern language (one string per pattern):

  numpy.float              a module-level symbol, matched after resolving import
                           aliases (`import numpy as np; np.float` matches,
                           `from numpy import float` matches, `numpy.float64` does not)
  pandas.read_csv(squeeze=)  a call to that symbol that passes the keyword `squeeze`
  .append()                a method call on a non-module receiver (`df.append(x)`)
  .append                  any attribute access named `append` on a non-module receiver
  .groupby(axis=)          a method call that passes the keyword `axis`
  .dt.weekofyear           a trailing attribute chain on any receiver

A bare name the code never binds (no import, assignment, parameter or
builtin) matches the symbol pattern whose last segment it equals, so
`select(...)` with a forgotten `from sqlalchemy import select` still counts
as the new API.

For method patterns, receivers that the code itself shows are a builtin with
that method (`rows = []` then `rows.append(x)`) are skipped, as are receivers
that resolve to an imported module (`sys.path.append`).
"""

from __future__ import annotations

import ast
import builtins
import re
from dataclasses import asdict, dataclass, field

from .items import ALIAS_TO_MODULE

_IDENT = re.compile(r"^[A-Za-z_]\w*$")
_BUILTIN_TYPES = {"list": list, "dict": dict, "set": set, "str": str, "tuple": tuple, "bytes": bytes, "frozenset": frozenset}
_BUILTIN_NAMES = set(dir(builtins))


@dataclass(frozen=True)
class Pattern:
    raw: str
    kind: str  # "symbol" | "method"
    path: tuple[str, ...]
    kwarg: str | None
    call: bool


def parse_pattern(raw: str) -> Pattern:
    s = raw.strip()
    kwarg = None
    call = False
    m = re.fullmatch(r"(.+?)\((?:\s*([A-Za-z_]\w*)\s*=\s*)?\)", s)
    if m:
        s, kwarg, call = m.group(1), m.group(2), True
    kind = "method" if s.startswith(".") else "symbol"
    path = tuple(s.lstrip(".").split("."))
    if not path or not all(_IDENT.match(p) for p in path):
        raise ValueError(f"bad API pattern {raw!r}")
    if kind == "symbol":
        path = (ALIAS_TO_MODULE.get(path[0], path[0]),) + path[1:]
        if "." in path[0]:
            path = tuple(path[0].split(".")) + path[1:]
    return Pattern(raw=raw, kind=kind, path=path, kwarg=kwarg, call=call)


@dataclass
class Match:
    pattern: str
    side: str
    lineno: int
    col: int
    snippet: str


@dataclass
class ApiLabel:
    label: str  # "new" | "old" | "hybrid" | "neither" | "no_code"
    method: str  # "ast" | "regex" | "none"
    old_matches: list[Match] = field(default_factory=list)
    new_matches: list[Match] = field(default_factory=list)
    parse_error: str | None = None

    @property
    def uses_old(self) -> bool:
        return bool(self.old_matches)

    @property
    def uses_new(self) -> bool:
        return bool(self.new_matches)

    def old_lines(self) -> set[int]:
        return {m.lineno for m in self.old_matches}

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "method": self.method,
            "parse_error": self.parse_error,
            "old_matches": [asdict(m) for m in self.old_matches],
            "new_matches": [asdict(m) for m in self.new_matches],
        }


def _combine(old: list[Match], new: list[Match]) -> str:
    if old and new:
        return "hybrid"
    if old:
        return "old"
    if new:
        return "new"
    return "neither"


class _Scope(ast.NodeVisitor):
    """Collects import bindings and builtin-typed names (file-wide approximation)."""

    def __init__(self) -> None:
        self.bindings: dict[str, str] = {}
        self.star_modules: list[str] = []
        self.name_types: dict[str, set[str]] = {}

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            if a.asname:
                self.bindings[a.asname] = a.name
            else:
                root = a.name.split(".")[0]
                self.bindings[root] = root

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level or not node.module:
            return
        for a in node.names:
            if a.name == "*":
                self.star_modules.append(node.module)
            else:
                self.bindings[a.asname or a.name] = f"{node.module}.{a.name}"

    def _note(self, name: str, typ: str) -> None:
        self.name_types.setdefault(name, set()).add(typ)

    @staticmethod
    def _value_type(v: ast.AST | None) -> str:
        if isinstance(v, (ast.List, ast.ListComp)):
            return "list"
        if isinstance(v, (ast.Dict, ast.DictComp)):
            return "dict"
        if isinstance(v, (ast.Set, ast.SetComp)):
            return "set"
        if isinstance(v, ast.Tuple):
            return "tuple"
        if isinstance(v, ast.JoinedStr) or (isinstance(v, ast.Constant) and isinstance(v.value, str)):
            return "str"
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in _BUILTIN_TYPES:
            return v.func.id
        return "other"

    def visit_Assign(self, node: ast.Assign) -> None:
        t = self._value_type(node.value)
        for tgt in node.targets:
            if isinstance(tgt, ast.Name):
                self._note(tgt.id, t)
            else:
                self._bind_target(tgt)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Name):
            t = self._ann_type(node.annotation)
            if node.value is not None and t == "other":
                t = self._value_type(node.value)
            self._note(node.target.id, t)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name):
            self._note(node.target.id, "other")
        self.generic_visit(node)

    @staticmethod
    def _ann_type(ann: ast.AST | None) -> str:
        if isinstance(ann, ast.Subscript):
            ann = ann.value
        if isinstance(ann, ast.Name):
            low = ann.id.lower()
            if low in _BUILTIN_TYPES:
                return low
        if isinstance(ann, ast.Attribute) and ann.attr.lower() in _BUILTIN_TYPES and isinstance(ann.value, ast.Name) and ann.value.id == "typing":
            return ann.attr.lower()
        return "other"

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._note(node.name, "other")
        args = node.args
        for a in args.posonlyargs + args.args + args.kwonlyargs:
            self._note(a.arg, self._ann_type(a.annotation))
        if args.vararg:
            self._note(args.vararg.arg, "tuple")
        if args.kwarg:
            self._note(args.kwarg.arg, "dict")
        self.generic_visit(node)

    visit_FunctionDef = _visit_func
    visit_AsyncFunctionDef = _visit_func

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._note(node.name, "other")
        self.generic_visit(node)

    def _bind_target(self, target: ast.AST | None) -> None:
        for n in ast.walk(target) if target is not None else []:
            if isinstance(n, ast.Name):
                self._note(n.id, "other")

    def visit_With(self, node: ast.With) -> None:
        for it in node.items:
            self._bind_target(it.optional_vars)
        self.generic_visit(node)

    visit_AsyncWith = visit_With

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self._note(node.name, "other")
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        self._bind_target(node.target)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._bind_target(node.target)
        self.generic_visit(node)

    def unbound(self, name: str) -> bool:
        """Never imported, assigned, defined or a builtin: the model used it without importing it."""
        return name not in self.bindings and name not in self.name_types and name not in _BUILTIN_NAMES and not self.star_modules

    def visit_For(self, node: ast.For) -> None:
        for n in ast.walk(node.target):
            if isinstance(n, ast.Name):
                self._note(n.id, "other")
        self.generic_visit(node)

    def known_builtin(self, name: str) -> str | None:
        types = self.name_types.get(name)
        if types and len(types) == 1:
            (t,) = types
            if t in _BUILTIN_TYPES:
                return t
        return None


def _attr_chain(node: ast.AST) -> tuple[ast.AST, list[str]]:
    attrs: list[str] = []
    while isinstance(node, ast.Attribute):
        attrs.append(node.attr)
        node = node.value
    attrs.reverse()
    return node, attrs


def _resolve(node: ast.AST, scope: _Scope) -> tuple[str, ...] | None:
    """Fully qualified dotted path for Name/Attribute chains rooted in an import."""
    base, attrs = _attr_chain(node)
    if not isinstance(base, ast.Name):
        return None
    if base.id in scope.bindings:
        return tuple(scope.bindings[base.id].split(".")) + tuple(attrs)
    if scope.star_modules and base.id not in _BUILTIN_NAMES and base.id not in scope.name_types:
        # Possibly provided by `from mod import *`; try the most recent star import.
        return tuple(scope.star_modules[-1].split(".")) + (base.id,) + tuple(attrs)
    return None


def _line(src_lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(src_lines):
        return src_lines[lineno - 1].strip()[:200]
    return ""


def _match_ast(tree: ast.AST, code: str, patterns: list[Pattern], side: str, bare_names: bool = True) -> list[Match]:
    scope = _Scope()
    scope.visit(tree)
    lines = code.splitlines()
    calls: dict[int, ast.Call] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            calls[id(n.func)] = n

    out: list[Match] = []
    seen: set[tuple[str, int, int]] = set()

    def add(p: Pattern, node: ast.AST) -> None:
        key = (p.raw, getattr(node, "lineno", 0), getattr(node, "col_offset", 0))
        if key in seen:
            return
        seen.add(key)
        ln = getattr(node, "lineno", 0)
        out.append(Match(pattern=p.raw, side=side, lineno=ln, col=getattr(node, "col_offset", 0), snippet=_line(lines, ln)))

    def call_ok(p: Pattern, node: ast.AST) -> bool:
        if not p.call:
            return True
        c = calls.get(id(node))
        if c is None:
            return False
        if p.kwarg is None:
            return True
        return any(k.arg == p.kwarg for k in c.keywords)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                full = tuple(f"{node.module}.{a.name}".split("."))
                for p in patterns:
                    if p.kind == "symbol" and not p.call and full == p.path:
                        add(p, node)
            continue
        if not isinstance(node, (ast.Name, ast.Attribute)):
            continue
        if not isinstance(getattr(node, "ctx", None), ast.Load):
            continue
        resolved = _resolve(node, scope)
        base, attrs = _attr_chain(node)
        for p in patterns:
            if p.kind == "symbol":
                if resolved == p.path and call_ok(p, node):
                    add(p, node)
                elif (bare_names and resolved is None and isinstance(base, ast.Name) and scope.unbound(base.id)
                      and tuple([base.id] + attrs) == p.path[-(len(attrs) + 1):] and len(p.path) > len(attrs) + 1
                      and call_ok(p, node)):
                    add(p, node)  # e.g. `select(...)` used without `from sqlalchemy import select`
            elif isinstance(node, ast.Attribute):
                base, attrs = _attr_chain(node)
                n = len(p.path)
                if attrs[-n:] != list(p.path) or len(attrs) < n:
                    continue
                # receiver = everything before the matched chain
                recv_attrs = attrs[: len(attrs) - n]
                if isinstance(base, ast.Name) and base.id in scope.bindings:
                    continue  # rooted in an imported module, e.g. sys.path.append
                if not recv_attrs:
                    if isinstance(base, (ast.List, ast.ListComp, ast.Dict, ast.Set, ast.Constant, ast.JoinedStr)):
                        typ = _Scope._value_type(base)
                        if typ in _BUILTIN_TYPES and hasattr(_BUILTIN_TYPES[typ], p.path[0]):
                            continue
                    if isinstance(base, ast.Name):
                        typ = scope.known_builtin(base.id)
                        if typ and hasattr(_BUILTIN_TYPES[typ], p.path[0]):
                            continue
                if call_ok(p, node):
                    add(p, node)
    out.sort(key=lambda m: (m.lineno, m.col))
    return out


def _regex_for(p: Pattern) -> re.Pattern[str]:
    if p.kind == "method":
        chain = r"\s*\.\s*".join(map(re.escape, p.path))
        tail = r"\s*\(" if p.call else r"(?!\w)"
        return re.compile(r"\.\s*" + chain + tail)
    root = p.path[0]
    aliases = {root} | {a for a, m in ALIAS_TO_MODULE.items() if m == root}
    alt = "|".join(sorted(map(re.escape, aliases)))
    rest = r"\.".join(map(re.escape, p.path[1:]))
    body = rf"(?<![\w.])(?:{alt})\.{rest}(?![\w])" if rest else rf"(?<![\w.])(?:{alt})(?![\w])"
    return re.compile(body)


def _match_regex(code: str, patterns: list[Pattern], side: str) -> list[Match]:
    out = []
    lines = code.splitlines()
    for p in patterns:
        rx = _regex_for(p)
        for i, line in enumerate(lines, 1):
            stripped = line.split("#", 1)[0]
            for m in rx.finditer(stripped):
                out.append(Match(pattern=p.raw, side=side, lineno=i, col=m.start(), snippet=line.strip()[:200]))
    out.sort(key=lambda m: (m.lineno, m.col))
    return out


def label_api(code: str | None, old_patterns: list[str], new_patterns: list[str], bare_names: bool = True) -> ApiLabel:
    """Label code as old / new / hybrid / neither with respect to the given patterns.

    bare_names=False turns off the unbound-bare-name rule (module docstring).
    """
    if code is None or not code.strip():
        return ApiLabel(label="no_code", method="none")
    old_p = [parse_pattern(p) for p in old_patterns]
    new_p = [parse_pattern(p) for p in new_patterns]
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as e:
        old = _match_regex(code, old_p, "old")
        new = _match_regex(code, new_p, "new")
        return ApiLabel(label=_combine(old, new), method="regex", old_matches=old, new_matches=new, parse_error=str(e))
    old = _match_ast(tree, code, old_p, "old", bare_names)
    new = _match_ast(tree, code, new_p, "new", bare_names)
    return ApiLabel(label=_combine(old, new), method="ast", old_matches=old, new_matches=new)
