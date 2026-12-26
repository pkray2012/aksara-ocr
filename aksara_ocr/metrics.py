"""Scores for OCR output against a reference transcription."""
from __future__ import annotations

import unicodedata
from collections import Counter


def levenshtein(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return "".join(ch for ch in text if not ch.isspace() and unicodedata.category(ch) != "Cf")



def align(gt: str, pred: str) -> list[tuple[str | None, str | None]]:
    """Levenshtein alignment as (gt_char, pred_char) pairs; None marks a gap."""
    n, m = len(gt), len(pred)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (gt[i - 1] != pred[j - 1]))
    pairs, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (gt[i - 1] != pred[j - 1]):
            pairs.append((gt[i - 1], pred[j - 1]))
            i -= 1
            j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            pairs.append((gt[i - 1], None))
            i -= 1
        else:
            pairs.append((None, pred[j - 1]))
            j -= 1
    return pairs[::-1]


def char_report(rows: list[dict], key: str = "app") -> dict:
    """Per-character recall at the right position, plus 'misplaced': the GT char was
    not aligned but the same char was emitted within 3 positions (order/position error)."""
    stats: dict[str, dict] = {}
    for r in rows:
        gt, pred = r["gt"], r[key]["pred"]
        pairs = align(gt, pred)
        pred_pos = 0
        for g, q in pairs:
            if g is not None:
                st = stats.setdefault(g, {"total": 0, "hit": 0, "misplaced": 0, "confused_with": Counter()})
                st["total"] += 1
                if q == g:
                    st["hit"] += 1
                elif g in pred[max(0, pred_pos - 3): pred_pos + 4]:
                    st["misplaced"] += 1
                elif q is not None:
                    st["confused_with"][q] += 1
            if q is not None:
                pred_pos += 1
    out = {}
    for ch, st in stats.items():
        out[ch] = {
            "name": unicodedata.name(ch, f"U+{ord(ch):04X}"),
            "total": st["total"],
            "recall_pct": round(100 * st["hit"] / st["total"], 1),
            "misplaced": st["misplaced"],
            "top_confusions": [(c, n) for c, n in st["confused_with"].most_common(3)],
        }
    return out
