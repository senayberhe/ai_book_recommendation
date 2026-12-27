"""Tests for application startup (app.py)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Runs in a fresh interpreter, because `settings` is built once at import time.
# The heavy vector-store module is stubbed so this needs no OpenAI/Chroma install
# (CI installs only the lightweight dependencies).
STARTUP_SCRIPT = """
import os, sys, types
import dotenv

os.environ.pop("TONE_WEIGHT", None)
# Pretend the project's .env file contains TONE_WEIGHT=0.25.
dotenv.load_dotenv = lambda *a, **k: os.environ.__setitem__("TONE_WEIGHT", "0.25") or True
stub = types.ModuleType("book_recommender.vector_store")
stub.get_vector_store = lambda *a, **k: None
sys.modules["book_recommender.vector_store"] = stub

import app  # noqa: F401
from book_recommender.config import settings

print(settings.tone_weight)
"""


def test_settings_from_dotenv_are_applied() -> None:
    """Regression: settings were read before .env was loaded, so .env values were ignored."""
    result = subprocess.run(
        [sys.executable, "-c", STARTUP_SCRIPT],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "0.25"
