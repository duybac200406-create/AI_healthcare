"""Reproducibility metadata for evaluation reports (ANTI-PATTERNS.md 3.6).

Records the code version (commit plus whether tracked files differ from
it), file hashes and the exact Ollama model (digest, quantization).
Git output is read as bytes: Vietnamese diffs are UTF-8 and the Windows
locale codec cannot decode them.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[3]


def sha256_file(path: Path) -> str:
    # Streamed in 1 MiB blocks: the medication store is about 5 GB.
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_bytes(*args: str) -> bytes | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def _git(*args: str) -> str | None:
    output = _git_bytes(*args)
    return None if output is None else output.decode("utf-8", errors="replace").strip()


def code_provenance() -> dict[str, Any]:
    tracked_changes = _git("status", "--porcelain", "--untracked-files=no")
    provenance: dict[str, Any] = {
        "git_commit": _git("rev-parse", "HEAD"),
        "tracked_files_modified": bool(tracked_changes),
    }
    if tracked_changes:
        diff = _git_bytes("diff", "HEAD") or b""
        provenance["tracked_diff_sha256"] = hashlib.sha256(diff).hexdigest()
    return provenance


def ollama_model_info(base_url: str, model: str) -> dict[str, Any]:
    info: dict[str, Any] = {"name": model, "digest": None, "quantization": None}
    try:
        with httpx.Client(timeout=10.0) as client:
            for entry in client.get(f"{base_url.rstrip('/')}/api/tags").json().get("models", []):
                if entry.get("name") == model or entry.get("model") == model:
                    info["digest"] = entry.get("digest")
            details = client.post(
                f"{base_url.rstrip('/')}/api/show", json={"model": model}
            ).json().get("details", {})
            info["quantization"] = details.get("quantization_level")
            info["parameter_size"] = details.get("parameter_size")
    except (httpx.HTTPError, ValueError):
        pass
    return info
