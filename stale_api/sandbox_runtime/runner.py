#!/usr/bin/env python3
"""Runs INSIDE the sandbox container. Standard library only.

Reads {"jobs": [...]} as JSON on stdin. Each job is run in its own temporary
directory and its own pytest subprocess, under a timeout. The runner prints
one JSON line per job on stdout:

  {"job_id": ..., "status": "ok"|"syntax_error"|"timeout"|"killed"|"runner_error",
   "report": {...from conftest_plugin...}, "syntax": {...}, "returncode": int,
   "stdout_tail": str, "stderr_tail": str, "duration_s": float}
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.join(HERE, "conftest_plugin.py")
RESERVED = {"solution.py", "test_solution.py", "conftest.py", "pytest.ini", "_report.json"}
TAIL = 2000


def _tail(path: str) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - TAIL))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _write(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def run_job(job: dict) -> dict:
    t0 = time.time()
    res: dict = {"job_id": job["job_id"]}
    code = job["code"]
    try:
        compile(code, "solution.py", "exec", dont_inherit=True)
    except SyntaxError as e:  # includes IndentationError / TabError
        res.update(status="syntax_error", syntax={"type": type(e).__name__, "msg": e.msg, "lineno": e.lineno})
        res["duration_s"] = round(time.time() - t0, 3)
        return res
    except ValueError as e:  # e.g. source contains null bytes
        res.update(status="syntax_error", syntax={"type": "ValueError", "msg": str(e), "lineno": None})
        res["duration_s"] = round(time.time() - t0, 3)
        return res

    workdir = os.path.realpath(tempfile.mkdtemp(prefix="job_"))
    try:
        for rel, content in (job.get("support_files") or {}).items():
            norm = os.path.normpath(rel)
            if os.path.isabs(norm) or norm.startswith("..") or norm in RESERVED:
                raise ValueError(f"bad support file path {rel!r}")
            _write(os.path.join(workdir, norm), content)
        _write(os.path.join(workdir, "solution.py"), code)
        _write(os.path.join(workdir, "test_solution.py"), job["test"])
        shutil.copyfile(PLUGIN, os.path.join(workdir, "conftest.py"))
        _write(os.path.join(workdir, "pytest.ini"), "[pytest]\naddopts =\n")
        report_path = os.path.join(workdir, "_report.json")
        out_path = os.path.join(workdir, "_stdout.txt")
        err_path = os.path.join(workdir, "_stderr.txt")
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": workdir,
            "TMPDIR": workdir,
            "PYTHONPATH": workdir,
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": workdir,
            "TZ": "UTC",
            "LC_ALL": "C.UTF-8",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "STALE_API_REPORT": report_path,
            "STALE_API_SOLUTION": os.path.join(workdir, "solution.py"),
            "STALE_API_PROBES": json.dumps(job.get("runtime_probes") or []),
        }
        cmd = [
            sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "-W", "always", "--tb=no", "-rN", "--rootdir", workdir, "test_solution.py",
        ]
        timeout = float(job.get("timeout_s") or 30)
        with open(out_path, "wb") as out, open(err_path, "wb") as err:
            proc = subprocess.Popen(cmd, cwd=workdir, env=env, stdout=out, stderr=err, start_new_session=True)
            try:
                proc.wait(timeout=timeout)
                status = "ok"
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                status = "timeout"
        if status == "ok" and proc.returncode is not None and proc.returncode < 0:
            status = "killed"  # usually the memory limit (SIGKILL)
        report = None
        if os.path.exists(report_path):
            try:
                with open(report_path, encoding="utf-8") as f:
                    report = json.load(f)
            except (OSError, json.JSONDecodeError):
                report = None
        if status == "ok" and report is None:
            status = "runner_error"
        res.update(
            status=status,
            returncode=proc.returncode,
            report=report,
            stdout_tail=_tail(out_path),
            stderr_tail=_tail(err_path),
        )
    except Exception as e:  # noqa: BLE001 - report harness problems, never crash the batch
        res.update(status="runner_error", error=f"{type(e).__name__}: {e}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    res["duration_s"] = round(time.time() - t0, 3)
    return res


def main() -> int:
    payload = json.load(sys.stdin)
    meta = {"python": sys.version.split()[0]}
    try:
        from importlib import metadata

        meta["packages"] = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    except Exception:  # noqa: BLE001
        pass
    print(json.dumps({"_meta": meta}), flush=True)
    for job in payload["jobs"]:
        print(json.dumps(run_job(job)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
