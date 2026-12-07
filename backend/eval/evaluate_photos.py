"""Measure photo-reading accuracy on YOUR photos (character error rate, lower is better).

1. Put photos in eval/photos/ (JPG/PNG/HEIC).
2. Write eval/photos/truth.csv with columns: file,lang,text
   text = exactly what is written in the photo (all lines, in reading order)
   e.g.  sign1.jpg,tel_Telu,రైల్వే స్టేషన్ ప్లాట్‌ఫామ్ 2
3. python eval/evaluate_photos.py            (try OCR_MAX_SIDE=1600 / 3000 to compare)
"""
import csv
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.vision.ocr import MAX_SIDE, PhotoOCR  # noqa: E402

DIR = Path(__file__).with_name("photos")


def clean(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    return "".join(c for c in t if not unicodedata.category(c).startswith("P") and not c.isspace())


def edits(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


rows = list(csv.DictReader((DIR / "truth.csv").open(encoding="utf-8")))
ocr, errs, chars = PhotoOCR(), 0, 0
print(f"Reading at up to {MAX_SIDE}px\n")
for r in rows:
    t0 = time.perf_counter()
    page = ocr.read((DIR / r["file"]).read_bytes(), r["lang"])
    hyp = " ".join(b["text"] for b in sorted(page["blocks"], key=lambda b: (b["box"][1], b["box"][0])))
    e, n = edits(clean(hyp), clean(r["text"])), len(clean(r["text"]))
    errs, chars = errs + e, chars + n
    print(f"{r['file']}: {100 * e / max(n, 1):.0f}% errors  ({time.perf_counter() - t0:.1f}s)\n  truth: {r['text']}\n  read : {hyp}\n")
print(f"Overall character error rate: {100 * errs / max(chars, 1):.1f}%")
