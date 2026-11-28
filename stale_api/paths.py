"""Repository-relative paths used across the package."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
RUNTIME_DIR = PACKAGE_DIR / "sandbox_runtime"
DOCKER_DIR = REPO_ROOT / "docker"
LOCK_DIR = REPO_ROOT / "envs" / "locks"
SCHEMA_PATH = REPO_ROOT / "schema" / "item.schema.json"
CONFIG_DIR = REPO_ROOT / "configs"
PROMPT_DIR = REPO_ROOT / "prompts"
