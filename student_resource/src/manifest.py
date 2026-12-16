"""Shared manifest-sidecar writer (CONTRACTS.md global rules): every stage writes
a <file>.manifest.json next to its output artifact. Reused by every stage
(folds, normalization, blocking, features, model) so the schema stays identical."""
import hashlib
import json
import subprocess
import time
import uuid


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "no-git-repo"


def write_manifest(output_path: str, stage: str, n_rows: int, runtime_s: float, config: dict | None = None):
    config = config or {}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    manifest = {
        "run_id": uuid.uuid4().hex[:12],
        "stage": stage,
        "config_hash": config_hash,
        "git_commit": _git_commit(),
        "n_rows": n_rows,
        "runtime_s": round(runtime_s, 3),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(f"{output_path}.manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest
