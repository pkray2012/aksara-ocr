"""Paths shared by the evaluators."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# NusaAksara (ACL 2025, non-commercial): evaluation only, never training. Fetched by eval/fetch_nusaaksara.py.
DATA = Path(os.environ.get("AKSARA_NUSAAKSARA", ROOT / "data" / "nusaaksara"))
OUT_ROOT = Path(os.environ.get("AKSARA_OUTPUTS", ROOT / "outputs"))


def nusaaksara(script: str) -> list[dict]:
    """Manifest rows of one script, without the rows whose transcription is Latin (label errors)."""
    path = DATA / "manifest.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found: run python eval/fetch_nusaaksara.py first")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [m for m in rows if m["script"] == script
            and sum(c.isascii() and c.isalpha() for c in m["transcription"]) <= 0.3 * max(1, len(m["transcription"]))]
