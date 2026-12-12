"""Shared test setup."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def _frame_cache_in_tmp(tmp_path_factory, monkeypatch):
    """Tests extract video frames into a pytest temp directory, never into the repo's .cache/frames."""
    from adplan import creative
    monkeypatch.setattr(creative, "CACHE_DIR", tmp_path_factory.getbasetemp() / "frames")
