#!/usr/bin/env python3
"""Javanese-script text corpus from jv.wikisource (CC BY-SA 4.0), for rendering training lines.

Leaves out every passage that also occurs in the NusaAksara test set (compared on the
consonant skeleton, so spelling differences do not hide a match). Test text is only used to
REMOVE training text. Output: data/jawa/corpus_v2/wikisource.jsonl.gz
"""
import gzip
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aksara_ocr.vocab import ScriptVocab  # noqa: E402
from eval.common import DATA  # noqa: E402

GRAM, CHUNK, PER_BOOK, TOTAL = 10, 110, 1500, 30000
SKIP = ("Pararaton", "AJA NYUPLIK", "Kajawen 52")


def skeleton(t):
    return "".join(c for c in t if 0xA984 <= ord(c) <= 0xA9B2)


def test_grams():
    g = set()
    for l in open(DATA / "manifest.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["script"] == "jawa":
            s = skeleton(r["transcription"])
            g.update(s[i:i + GRAM] for i in range(len(s) - GRAM + 1))
    return g


def leaks(t, grams):
    s = skeleton(t)
    return any(s[i:i + GRAM] in grams for i in range(len(s) - GRAM + 1))


def clean_wiki(t):
    t = re.sub(r"<noinclude>.*?</noinclude>|<ref[^>]*>.*?</ref>|<!--.*?-->", "\n", t, flags=re.S)
    t = re.sub(r"\{\{\s*([\ua9c1-\ua9cd])\s*\}\}", r"\1", t)
    t = t.replace("{{!lb}}", "")
    return t


def main():
    vocab = set(ScriptVocab("jawa").char_to_label)
    grams, rnd = test_grams(), random.Random(1)
    books, dropped, seen = defaultdict(list), Counter(), set()
    for line in open(ROOT / ".cache/wikisource/jv/aksara.jsonl", encoding="utf-8"):
        p = json.loads(line)
        if p["ns"] not in ("0", "250") or (p["ns"] == "250" and p["q"] not in ("3", "4")) or any(s in p["title"] for s in SKIP):
            continue
        book = p["title"].rsplit("/", 1)[0]
        for run in re.findall(r"[\ua980-\ua9df\u200b-\u200d ]{12,}", clean_wiki(p["text"])):
            run = "".join(c for c in run if ord(c) >= 0xA980)
            starts = [i for i, c in enumerate(run) if (0xA984 <= ord(c) <= 0xA9B2 and (i == 0 or run[i - 1] != "\ua9c0")) or 0xA9C1 <= ord(c) <= 0xA9DF]
            a = 0
            while a < len(run) - 11:
                b = max([s for s in starts if a < s <= a + CHUNK] or [len(run)]) if len(run) - a > CHUNK else len(run)
                t, a = run[a:b], b
                if len(t) < 12 or len(t) > CHUNK + 20:
                    continue
                if not set(t) <= vocab:
                    dropped["char outside vocab"] += 1
                elif t in seen:
                    dropped["duplicate"] += 1
                elif leaks(t, grams):
                    dropped["in test set"] += 1
                else:
                    seen.add(t)
                    books[book].append(t)
    rows = []
    for b, ts in books.items():
        rnd.shuffle(ts)
        rows += [{"text": t, "source": b} for t in ts[:PER_BOOK]]
    rnd.shuffle(rows)
    rows = rows[:TOTAL]
    out = ROOT / "data/jawa/corpus_v2/wikisource.jsonl.gz"
    with gzip.GzipFile(out, "wb", mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode())
    n = Counter(c for r in rows for c in r["text"])
    tot = sum(n.values())
    print("books", len(books), "chunks", len(rows), "chars", tot, "dropped", dict(dropped), f"{out.stat().st_size / 1e6:.1f} MB")
    print("per 1000:", " ".join(f"{c}{1000 * n[c] / tot:.1f}" for c in "ꦼꦺꦝꦛꦉꦊꦽꦟꦑꦯꦓꦦꦨꦡꦿꦾ꧀ꦁꦂꦃ꧈꧉"))
    print("letters never seen:", "".join(sorted(vocab - set(n))))


if __name__ == "__main__":
    main()
