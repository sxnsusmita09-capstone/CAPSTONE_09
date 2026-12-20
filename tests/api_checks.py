"""Executable API verification script."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

    raise SystemExit(
        pytest.main([
            str(ROOT / "tests" / "test_api.py"),
            "-v",
            "--tb=short",
        ])
    )
