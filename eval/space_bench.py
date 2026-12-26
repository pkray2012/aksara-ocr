"""Sunda word spaces across the cuts of long lines: render long one-line sentences (long enough
for split_long_line to cut them), run the Lens pipeline, count lines that are exact WITH word
spaces, and lines whose letters are right but spaces wrong.

    python eval/space_bench.py [--n 80] [--set v2.5]
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aksara_ocr import pipeline as lens  # noqa: E402
from aksara_ocr.models import default_set  # noqa: E402
from eval import synthetic_stress as st  # noqa: E402

ev = st.ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--set", default=None, help="model set (default: the default set)")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    a.set = a.set or default_set()
    rng = random.Random(a.seed)
    random.seed(a.seed)
    repo, gs, vocab = st.load_generator("sunda")
    chars = set(vocab.label_to_char.values()) | {" "}
    sents = [" ".join("".join(c for c in (r.get("unicode_raw") or "") if c in chars).split())
             for r in gs.load_natural_corpus("sunda", "test")]
    sents = [s for s in sents if len(s.split()) >= 4]
    fonts_all = [p for p in gs.FONTS_MAP["sunda"] if p.exists()]
    fonts = gs.font_split(fonts_all, "train") + gs.font_split(fonts_all, "val")
    ok = letters_ok = cut = tried = 0
    while tried < a.n:
        s = " ".join(rng.sample(sents, 2))[: rng.randint(70, 140)].rsplit(" ", 1)[0]
        font = rng.choice(fonts)
        if not gs.fonts_covering(s, [font]):
            continue
        tried += 1
        img = st.render([s], font)
        if rng.random() < 0.5:
            img = st.degrade(img, "photo", rng)
        r = lens.run_pipeline(img, "sunda", a.set, "auto", False, lens.DEFAULT_PREP)
        cut += any(len(l["chunks"]) > 1 for l in r["lines"])
        pred = " ".join(r["text"].split())
        ok += pred == s
        letters_ok += ev.clean(pred) == ev.clean(s)
        if ev.clean(pred) == ev.clean(s) and pred != s and a.show:
            print("GT  ", s, "\nPRED", pred, [len(l["chunks"]) for l in r["lines"]])
    print(f"{tried} lines ({cut} cut): exact with spaces {ok}, letters right {letters_ok}, "
          f"letters right but spaces wrong {letters_ok - ok}")


if __name__ == "__main__":
    main()
