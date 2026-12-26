#!/usr/bin/env python3
"""Cut page scans into text lines and give every line its human transcription.

The transcription is per page without line breaks, so: segment lines, read them with the
current OCR model, align the whole page reading to the page text, and keep only lines where
the reading and the human text agree well. The label is always the HUMAN text; the model only
decides where a line starts and ends.

    build_lines.py --shard 0/6 --out .cache/wikisource/lines
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aksara_ocr import metrics as ev  # noqa: E402
from aksara_ocr import pipeline as lens  # noqa: E402
from aksara_ocr.models import default_set  # noqa: E402
from aksara_ocr.orthography import canonical_sort_jawa  # noqa: E402

CACHE = ROOT / ".cache" / "wikisource"
LINE_H = 96  # stored crop height


def page_text(wiki: str) -> str:
    t = re.sub(r"<noinclude>.*?</noinclude>", "", wiki, flags=re.S)
    t = re.sub(r"<ref[^>]*>.*?</ref>|<!--.*?-->|\[\[(?:File|Gambar|Barkas|Berkas):[^\]]*\]\]", "", t, flags=re.S)
    t = re.sub(r"\{\{\s*rh\s*\|[^{}]*\}\}", "", t)
    t = re.sub(r"\{\{\s*([\ua9c1-\ua9cd])\s*\}\}", r"\1", t)  # {{꧄}} style pada templates
    t = "".join(c for c in t if 0xA980 <= ord(c) <= 0xA9DF or 0x30 <= ord(c) <= 0x39 and False)
    return canonical_sort_jawa(ev.clean(t))


def deskew(g: np.ndarray) -> np.ndarray:
    f = 600 / g.shape[1]
    m = lens._ink_mask(cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)).astype(np.float32)
    h, w = m.shape
    m = m[int(h * 0.06):int(h * 0.94), int(w * 0.06):int(w * 0.94)]
    h, w = m.shape

    def score(a):
        r = cv2.warpAffine(m, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1), (w, h)).sum(axis=1)
        return float(((r[1:] - r[:-1]) ** 2).sum())
    best = max(np.arange(-2.4, 2.41, 0.4), key=score)
    best = max(np.arange(best - 0.3, best + 0.31, 0.1), key=score)
    if abs(best) < 0.05:
        return g
    H, W = g.shape
    return cv2.warpAffine(g, cv2.getRotationMatrix2D((W / 2, H / 2), float(best), 1), (W, H),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def runs(flags: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def columns(mask: np.ndarray) -> list[tuple[int, int]]:
    """Split a two-column page at an empty gutter near the middle."""
    h, w = mask.shape
    col = mask[int(h * .1):int(h * .9)].mean(axis=0)
    gaps = [(b - a, a, b) for a, b in runs(col < 0.004) if 0.35 * w < (a + b) / 2 < 0.65 * w and b - a > 0.012 * w]
    if gaps and col[: int(w * .35)].mean() > 0.02 and col[int(w * .65):].mean() > 0.02:
        _, a, b = max(gaps)
        return [(0, (a + b) // 2), ((a + b) // 2, w)]
    return [(0, w)]


def text_lines(mask: np.ndarray) -> list[tuple[int, int, int]]:
    """(top, bottom, pitch) of every line. Old prints are set so tight that marks of
    neighbouring lines touch, so rows are never empty: use the peaks of the row profile."""
    h, w = mask.shape
    row = mask.sum(axis=1).astype(np.float32)
    if row.sum() == 0:
        return []
    r = row - cv2.GaussianBlur(row.reshape(-1, 1), (1, 0 or 301), 60).ravel()
    ac = np.correlate(r, r, "full")[h - 1:]
    lo, hi = max(18, int(h * 0.012)), int(h * 0.09)
    seg = ac[lo:hi]
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] > seg[i + 1]]
    if not peaks:
        return []
    top = max(seg[i] for i in peaks)
    if top <= 0:  # no repeating rows: picture, title page
        return []
    pitch = lo + next(i for i in peaks if seg[i] >= 0.75 * top)
    s = cv2.GaussianBlur(row.reshape(-1, 1), (1, 0 or (int(pitch) | 1)), pitch * 0.13).ravel()
    cand = [y for y in range(1, h - 1) if s[y] >= s[y - 1] and s[y] > s[y + 1] and s[y] > 0.18 * np.percentile(s, 95)]
    keep: list[int] = []
    for y in sorted(cand, key=lambda y: -s[y]):
        if all(abs(y - k) >= 0.62 * pitch for k in keep):
            keep.append(y)
    out = []
    for y in sorted(keep):
        a, b = max(0, int(y - 0.62 * pitch)), min(h, int(y + 0.62 * pitch))
        a = a + int(np.argmin(s[a:max(a + 1, int(y - 0.3 * pitch))]))
        lower = int(min(h - 1, y + 0.3 * pitch))
        b = lower + int(np.argmin(s[lower:max(lower + 1, b)]))
        out.append((a, b, pitch))
    return out


def crop_line(g: np.ndarray, mask: np.ndarray, x0: int, x1: int, a: int, b: int, pitch: int) -> np.ndarray | None:
    pad = int(0.16 * pitch)
    a, b = max(0, a - pad), min(g.shape[0], b + pad)
    cols = np.where(mask[a:b, x0:x1].sum(axis=0) > 1)[0]
    if cols.size < 10:
        return None
    # drop margin notes / verse numbers and page rules: keep the widest run of ink
    act = np.zeros(x1 - x0, bool)
    act[cols] = True
    act = cv2.dilate(act.astype(np.uint8).reshape(1, -1), np.ones((1, int(1.6 * pitch) | 1), np.uint8)).ravel() > 0
    s, e = max(runs(act), key=lambda t: t[1] - t[0])
    inside = cols[(cols >= s) & (cols < e)]
    p = int(0.12 * pitch)
    return g[a:b, max(0, x0 + int(inside[0]) - p): min(g.shape[1], x0 + int(inside[-1]) + p)]


def align(ocr: str, ref: str) -> np.ndarray:
    """pos[i] = index in ref where ocr[:i] ends, on a cheapest path; skipping ref text before
    the first and after the last line is free (headers the segmentation did not find)."""
    n, m = len(ocr), len(ref)
    o, r = np.frombuffer(ocr.encode("utf-32-le"), np.uint32), np.frombuffer(ref.encode("utf-32-le"), np.uint32)
    D = np.zeros((n + 1, m + 1), np.int32)
    D[:, 0] = np.arange(n + 1)
    k = np.arange(m + 1)
    for i in range(1, n + 1):
        t = np.minimum(D[i - 1, 1:] + 1, D[i - 1, :-1] + (r != o[i - 1]))
        t = np.concatenate([[i], t])
        D[i] = np.minimum.accumulate(t - k) + k
    pos = np.zeros(n + 1, np.int32)
    j = int(np.argmin(D[n]))
    i = n
    while i > 0:
        pos[i] = j
        if j and D[i, j] == D[i - 1, j - 1] + (r[j - 1] != o[i - 1]):
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    pos[0] = j
    return pos


def boundaries(ref: str) -> np.ndarray:
    ok = [0]
    for i, ch in enumerate(ref):
        c = ord(ch)
        if i and (0xA984 <= c <= 0xA9B2 or 0xA9C1 <= c <= 0xA9DF):
            ok.append(i)
    return np.array(ok + [len(ref)])


def split_reference(reads: list[str], ref: str) -> list[str]:
    pos = align("".join(reads), ref)
    cuts, c = [int(pos[0])], 0
    for t in reads:
        c += len(t)
        cuts.append(int(pos[c]))
    ok = boundaries(ref)
    L = ev.levenshtein
    for i in range(len(cuts)):
        near = [int(b) for b in ok[np.argsort(abs(ok - cuts[i]))[:7]] if abs(b - cuts[i]) <= 7]
        if not near:
            continue
        before, after = reads[i - 1][-9:] if i else "", reads[i][:9] if i < len(reads) else ""

        def cost(b):
            x = L(before, ref[max(0, b - len(before)):b]) if before else 0
            y = L(after, ref[b:b + len(after)]) if after else 0
            return x + y + 0.05 * abs(b - cuts[i])
        cuts[i] = min(near, key=cost)
    return [ref[a:b] if b > a else "" for a, b in zip(cuts, cuts[1:])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", type=Path, default=CACHE / "lines")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-cer", type=float, default=0.30)
    ap.add_argument("--model-set", default=None, help="model set used to align transcriptions with lines (default: the default set)")
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))
    books = json.loads((CACHE / "pages" / "books.json").read_text())
    texts = {}
    for line in open(CACHE / "jv" / "aksara.jsonl", encoding="utf-8"):
        p = json.loads(line)
        texts[p["title"].split(":", 1)[-1]] = p["text"]
    # shard first, then skip finished pages: the other way round the page list shifts between
    # runs and two shards process the same page (2.6k duplicated lines in the V2.4 package)
    files = [f for f in sorted(CACHE.glob("pages/*/*.jpg"))[si::sn] if not (a.out / "done" / f"{f.parent.name}_{f.stem}").exists()]
    (a.out / "done").mkdir(parents=True, exist_ok=True)
    if a.limit:
        files = files[:: max(1, len(files) // a.limit)][: a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    ocr = lens.get_model(a.model_set or default_set(), "jawa")
    st = Counter()
    with open(a.out / f"lines_{si}.jsonl", "a", encoding="utf-8") as fo:
        for f in files:
            bid, page = f.parent.name, f.stem
            done = a.out / "done" / f"{bid}_{page}"
            ref = page_text(texts.get(f"{books[bid]['name']}/{page}", ""))
            g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if g is None or len(ref) < 60:
                done.touch()
                continue
            g = lens.flatten_light(lens.remove_dots(deskew(g)))
            mask = lens._ink_mask(g)
            crops, reads = [], []
            for x0, x1 in columns(mask):
                for top, bottom, pitch in text_lines(mask[:, x0:x1]):
                    c = crop_line(g, mask, x0, x1, top, bottom, pitch)
                    if c is None or c.shape[1] < 1.5 * c.shape[0]:
                        continue
                    labels = [l for u, v in lens.split_long_line(c) for l in lens.recognize(ocr, c[:, u:v], False)["labels"]]
                    crops.append(c)
                    reads.append(ev.clean(ocr.to_unicode(labels)))
            if not reads:
                done.touch()
                continue
            st["pages"] += 1
            for i, (c, o, t) in enumerate(zip(crops, reads, split_reference(reads, ref))):
                st["lines"] += 1
                if len(t) < 4 or not set(t) <= ocr.vocab:
                    st["short/oov"] += 1
                    continue
                cer = ev.levenshtein(o, t) / len(t)
                ends = ev.levenshtein(o[:6], t[:6]) <= 3 and ev.levenshtein(o[-6:], t[-6:]) <= 3
                if cer > a.max_cer or not ends:
                    st["rejected"] += 1
                    continue
                st["kept"] += 1
                st["chars"] += len(t)
                st["errs"] += ev.levenshtein(o, t)
                name = f"{bid}_{page}_{i:02d}.png"
                k = LINE_H / c.shape[0]
                small = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
                # 1 bit, dark ink on white: inference binarises anyway, and the set stays small
                bw = np.where(lens._ink_mask(small), 0, 255).astype(np.uint8)
                (a.out / bid).mkdir(exist_ok=True)
                cv2.imwrite(str(a.out / bid / name), bw, [cv2.IMWRITE_PNG_BILEVEL, 1, cv2.IMWRITE_PNG_COMPRESSION, 9])
                fo.write(json.dumps({"file": f"{bid}/{name}", "text": t, "read": o, "cer": round(cer, 3)}, ensure_ascii=False) + "\n")
            fo.flush()
            done.touch()  # only once the page's lines are written (a crash mid-page redoes it)
            print(bid, page, dict(st), flush=True)


if __name__ == "__main__":
    main()
