"""Removed APIs outside an item's own target (configs/removed_apis.yaml).

An item tests one old API. Models also reach for other APIs that are gone in
the pinned versions, e.g. `pd.compat.StringIO` while answering the read_csv
item. Those samples land in `new_api_fail` / `unrelated_fail`, which hides why
they failed. This module records them next to the item labels:

  other_stale        hits: [{api, library, lines, crashed}]
  uses_other_stale   any hit
  other_stale_crash  the sample's crash was caused by one of them

A static hit is an AST match (bare unbound names don't count here). A crash
counts when its message matches the entry's `crash` regex, or it is on a line
with a static hit and the message names the API. Entries whose key is one of
the item's own old-pattern names are skipped for that item.

`check-removed-apis` verifies the list: every entry's `check` must raise in
each pinned image that has the library, and the crash rule must recognise it.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from .api_match import label_api, parse_pattern
from .items import Item
from .paths import CONFIG_DIR

DEFAULT_PATH = CONFIG_DIR / "removed_apis.yaml"
_KWARG = re.compile(r"\(\s*([A-Za-z_]\w*)\s*=\s*\)\s*$")


@dataclass(frozen=True)
class RemovedApi:
    library: str
    api: str
    key: str
    static: tuple[str, ...]
    crash: re.Pattern[str] | None
    check: str  # full snippet, preamble included

    def recognises(self, message: str, on_static_line: bool) -> bool:
        if self.crash is not None and self.crash.search(message):
            return True
        return on_static_line and self.key in message


def _key(api: str) -> str:
    m = _KWARG.search(api)
    return m.group(1) if m else api.split("(")[0].strip().split(".")[-1]


@lru_cache(maxsize=None)
def load_removed_apis(path: str | None = None) -> tuple[RemovedApi, ...]:
    cfg = yaml.safe_load(Path(path or DEFAULT_PATH).read_text()) or {}
    out: list[RemovedApi] = []
    for lib, spec in cfg.items():
        pre = spec.get("preamble") or f"import {lib}"
        for sym in spec.get("symbols") or []:
            parse_pattern(sym)
            mod = sym.rsplit(".", 1)[0]
            out.append(RemovedApi(lib, sym, _key(sym), (sym,), None, f"import {mod}\n{sym}"))
        for e in spec.get("apis") or []:
            static = tuple(e.get("static") or ())
            for s in static:
                parse_pattern(s)
            if not static and not e.get("crash"):
                raise ValueError(f"removed API {e['api']!r} needs `static` or `crash`")
            crash = re.compile(e["crash"]) if e.get("crash") else None
            out.append(RemovedApi(lib, e["api"], e.get("key") or _key(e["api"]), static, crash, f"{pre}\n{e['check']}"))
    seen: dict[str, str] = {}
    for e in out:
        for name in {e.api, *e.static}:
            if name in seen:
                raise ValueError(f"{name!r} appears twice in {path or DEFAULT_PATH}")
            seen[name] = e.api
    return tuple(out)


def _item_keys(item: Item) -> set[str]:
    keys = set()
    for raw in item.old_patterns:
        p = parse_pattern(raw)
        keys.add(p.kwarg or p.path[-1])
    return keys


def entries_for(item: Item, entries: tuple[RemovedApi, ...] | None = None) -> list[RemovedApi]:
    skip = _item_keys(item)
    return [e for e in (entries if entries is not None else load_removed_apis()) if e.key not in skip]


def find_other_stale(item: Item, code: str | None, crash: dict | None,
                     entries: tuple[RemovedApi, ...] | None = None) -> dict[str, Any]:
    use = entries_for(item, entries)
    hits: dict[str, dict[str, Any]] = {}
    if code:
        by_pattern = {p: e for e in use for p in e.static}
        if by_pattern:
            lab = label_api(code, list(by_pattern), [], bare_names=False)
            for m in lab.old_matches:
                e = by_pattern[m.pattern]
                h = hits.setdefault(e.api, {"api": e.api, "library": e.library, "lines": [], "crashed": False})
                if m.lineno not in h["lines"]:
                    h["lines"].append(m.lineno)
    if crash:
        message = f"{crash.get('exc_type')}: {crash.get('exc_msg') or ''}"
        line = crash.get("solution_line")
        for e in use:
            h = hits.get(e.api)
            if e.recognises(message, h is not None and line in h["lines"]):
                h = hits.setdefault(e.api, {"api": e.api, "library": e.library, "lines": [], "crashed": False})
                h["crashed"] = True
    found = sorted(hits.values(), key=lambda h: (min(h["lines"], default=0), h["api"]))
    return {"other_stale": found, "uses_other_stale": bool(found), "other_stale_crash": any(h["crashed"] for h in found)}


_RUNNER = r"""
import importlib.util, json, sys, warnings
warnings.simplefilter("ignore")
out = {}
for c in json.loads(sys.stdin.read()):
    if importlib.util.find_spec(c["library"]) is None:
        out[c["api"]] = None
        continue
    try:
        exec(compile(c["code"], "<check>", "exec"), {})
        out[c["api"]] = {"raised": False, "error": ""}
    except Exception as e:
        out[c["api"]] = {"raised": True, "error": f"{type(e).__name__}: {e}"}
print(json.dumps(out))
"""


def _run_checks(tag: str, entries: tuple[RemovedApi, ...], docker: str) -> dict[str, dict | None]:
    payload = json.dumps([{"api": e.api, "library": e.library, "code": e.check} for e in entries])
    cmd = [docker, "run", "--rm", "-i", "--network", "none", "--read-only", "--tmpfs", "/tmp",
           "--cap-drop", "ALL", "--user", "65534:65534", "-e", "HOME=/tmp", tag, "python", "-I", "-c", _RUNNER]
    r = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"check run failed in {tag}:\n{r.stderr[-2000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def verify(items: dict[str, Item], docker: str = "docker", entries: tuple[RemovedApi, ...] | None = None) -> list[dict]:
    """Run every entry's check in every pinned image; return one row per entry."""
    from .envs import Env, ensure_image

    entries = entries if entries is not None else load_removed_apis()
    rows = {e.api: {"api": e.api, "library": e.library, "key": e.key, "static": list(e.static),
                    "envs": {}, "problems": []} for e in entries}
    for e in entries:
        if e.static and not label_api(e.check, list(e.static), [], bare_names=False).uses_old:
            rows[e.api]["problems"].append("static patterns don't match the check snippet")
    for env in sorted({Env(i.pins) for i in items.values()}, key=lambda x: x.key):
        res = _run_checks(ensure_image(env, docker), entries, docker)
        for e in entries:
            got = res.get(e.api)
            if got is None:
                continue
            row = rows[e.api]
            row["envs"][env.describe()] = got["error"] or "no error"
            if not got["raised"]:
                row["problems"].append(f"runs without error under {env.describe()}: not removed there")
            elif not e.recognises(got["error"], bool(e.static)):
                row["problems"].append(f"crash rule doesn't recognise the error under {env.describe()}: {got['error'][:200]}")
    out = []
    for row in rows.values():
        if not row["envs"]:
            row["problems"].append("library not installed in any pinned image")
        row["ok"] = not row["problems"]
        out.append(row)
    return out
