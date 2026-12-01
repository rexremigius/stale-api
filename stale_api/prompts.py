"""Prompt templates: prompts/<condition>.yaml -> chat messages.

A template file looks like:

    condition: no_docs
    system: |
      You are an expert Python programmer...
    user: |
      {{task}}

Placeholders: {{task}} {{doc_snippet}} {{changelog}} {{library}} {{old_api}}
{{new_api}} {{padding}}. Double braces keep code in doc snippets (dicts, f-strings) from
clashing with the template syntax. Varun owns the templates for each
docs condition; the harness only needs `no_docs` for the prior-strength runs.

A template that uses {{padding}} names its padding text with `padding_file:` (a path
relative to prompts/). It is loaded once, so every runner that calls `render(item)`
(generate, api-generate, gemini-generate) sends exactly the same padded prompt.
See docs/PROMPTS.md for the conditions.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from .items import Item
from .paths import PROMPT_DIR

_PLACEHOLDER = re.compile(r"\{\{\s*(\w+)\s*\}\}")
FIELDS = ("task", "doc_snippet", "changelog", "library", "old_api", "new_api", "padding")


@dataclass
class Template:
    condition: str
    system: str | None
    user: str
    source: str
    padding: str | None = None  # from `padding_file:`; used when render() gets no padding

    def render(self, item: Item, padding: str | None = None) -> list[dict[str, str]]:
        if padding is None:
            padding = self.padding or ""
        if not padding.strip() and "padding" in _PLACEHOLDER.findall((self.system or "") + self.user):
            raise ValueError(f"{self.source}: uses {{{{padding}}}} but no padding text was given (set padding_file:)")
        values = {
            "task": item.task.strip(),
            "doc_snippet": item.doc_snippet.strip(),
            "changelog": (item.raw.get("changelog") or "").strip(),
            "library": item.library,
            "old_api": item.old_api,
            "new_api": item.new_api,
            "padding": padding.strip(),
        }

        def sub(text: str) -> str:
            def rep(m: re.Match[str]) -> str:
                key = m.group(1)
                if key not in values:
                    raise KeyError(f"{self.source}: unknown placeholder {{{{{key}}}}}")
                return values[key]

            return _PLACEHOLDER.sub(rep, text).strip()

        msgs = []
        if self.system:
            msgs.append({"role": "system", "content": sub(self.system)})
        msgs.append({"role": "user", "content": sub(self.user)})
        return msgs


def load_template(condition_or_path: str) -> Template:
    p = Path(condition_or_path)
    if not p.suffix:
        p = PROMPT_DIR / f"{condition_or_path}.yaml"
    data = yaml.safe_load(p.read_text())
    if not isinstance(data, dict) or "user" not in data:
        raise ValueError(f"{p}: template needs at least a `user:` key")
    for key in _PLACEHOLDER.findall((data.get("system") or "") + data["user"]):
        if key not in FIELDS:
            raise ValueError(f"{p}: unknown placeholder {{{{{key}}}}}; allowed: {', '.join(FIELDS)}")
    padding = None
    if data.get("padding_file"):
        pf = Path(data["padding_file"])
        pf = pf if pf.is_absolute() else p.parent / pf
        padding = pf.read_text(encoding="utf-8")
    return Template(condition=data.get("condition", p.stem), system=data.get("system"), user=data["user"],
                    source=str(p), padding=padding)


def prompt_sha(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()[:16]
