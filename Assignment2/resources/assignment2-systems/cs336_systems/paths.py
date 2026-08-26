"""Repo-relative paths for experiments and artifacts."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
ASSIGNMENT_ROOT = PACKAGE_ROOT.parent
RESULTS_ROOT = ASSIGNMENT_ROOT / "results"
CACHE_ROOT = ASSIGNMENT_ROOT / ".torch_compile_cache"


def chapter_results(chapter: str) -> Path:
    path = RESULTS_ROOT / chapter
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_torch_compile_cache() -> Path:
    """Use a project-local cache dir when /tmp is not writable (common on shared servers)."""
    for name in ("inductor", "triton", "tmp"):
        (CACHE_ROOT / name).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(CACHE_ROOT / "inductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(CACHE_ROOT / "triton"))
    os.environ.setdefault("TMPDIR", str(CACHE_ROOT / "tmp"))
    return CACHE_ROOT
