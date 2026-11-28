"""Run jobs in the locked-down sandbox container (or, for development only, on the host)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .paths import RUNTIME_DIR

CONTAINER_RUNTIME = "/opt/stale_api_runtime"


@dataclass
class SandboxConfig:
    docker: str = "docker"
    memory: str = "1g"
    cpus: str = "1"
    pids_limit: int = 256
    tmpfs_size: str = "512m"
    job_timeout_s: float = 30.0
    batch_size: int = 25
    workers: int = 4
    use_docker: bool = True


def runtime_sha() -> str:
    h = hashlib.sha256()
    for p in sorted(RUNTIME_DIR.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _docker_cmd(image: str, cfg: SandboxConfig, name: str) -> list[str]:
    return [
        cfg.docker, "run", "--rm", "-i",
        "--name", name,
        "--network", "none",
        "--memory", cfg.memory, "--memory-swap", cfg.memory,
        "--cpus", str(cfg.cpus),
        "--pids-limit", str(cfg.pids_limit),
        "--read-only",
        "--tmpfs", f"/tmp:rw,exec,nosuid,size={cfg.tmpfs_size}",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "65534:65534",
        "-e", "HOME=/tmp",
        "-v", f"{RUNTIME_DIR}:{CONTAINER_RUNTIME}:ro",
        image,
        "python", "-I", f"{CONTAINER_RUNTIME}/runner.py",
    ]


def _run_batch(image: str | None, jobs: list[dict], cfg: SandboxConfig) -> tuple[dict, list[dict]]:
    payload = json.dumps({"jobs": jobs})
    budget = sum(float(j.get("timeout_s") or cfg.job_timeout_s) for j in jobs) + 60 + 3 * len(jobs)
    name = f"stale-api-{uuid.uuid4().hex[:12]}"
    if cfg.use_docker:
        if image is None:
            raise ValueError("docker mode needs an image")
        cmd = _docker_cmd(image, cfg, name)
    else:
        cmd = [sys.executable, "-I", str(RUNTIME_DIR / "runner.py")]
    try:
        r = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=budget)
        stdout, stderr, rc = r.stdout, r.stderr, r.returncode
    except subprocess.TimeoutExpired as e:
        if cfg.use_docker:
            subprocess.run([cfg.docker, "kill", name], capture_output=True)
        stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr, rc = f"batch exceeded {budget:.0f}s", -1
    meta: dict = {}
    by_id: dict[str, dict] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "_meta" in obj:
            meta = obj["_meta"]
        elif "job_id" in obj:
            by_id[obj["job_id"]] = obj
    results = []
    for j in jobs:
        res = by_id.get(j["job_id"])
        if res is None:
            res = {
                "job_id": j["job_id"],
                "status": "runner_error",
                "error": f"no result from sandbox (rc={rc}): {stderr[-1500:]}",
            }
        results.append(res)
    return meta, results


def run_jobs(image: str | None, jobs: list[dict], cfg: SandboxConfig) -> tuple[dict, list[dict]]:
    """Run jobs in batches, `cfg.workers` containers at a time. Results keep job order."""
    for j in jobs:
        j.setdefault("timeout_s", cfg.job_timeout_s)
    batches = [jobs[i : i + cfg.batch_size] for i in range(0, len(jobs), cfg.batch_size)]
    if not batches:
        return {}, []
    meta: dict = {}
    out: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as ex:
        for m, res in ex.map(lambda b: _run_batch(image, b, cfg), batches):
            meta = meta or m
            out.extend(res)
    return meta, out
