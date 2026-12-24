"""Regression tests for local tools and bounded artifact readers."""
from pathlib import Path


def test_no_format_service():
    assert not (Path(__file__).resolve().parents[3] / "misc" / "format_server.py").exists()
