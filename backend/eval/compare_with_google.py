"""How close is BhashaSetu to Google Translate? Measured, not guessed.

1. Open eval/google_compare.csv (columns: src,tgt,source,reference,google).
2. For each row, paste the sentence into translate.google.com and copy Google's output into
   the 'google' column. 'reference' = a correct human translation (fill in what you can;
   rows without one still count for the 'agreement' score).
3. python eval/compare_with_google.py

Scores use chrF (0-100, character overlap with the reference, the standard metric for Indian
languages). "Parity" = our score / Google's score; 100% means equal quality.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sacrebleu  # noqa: E402

from app.main import get_router, translate_many  # noqa: E402

path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("google_compare.csv"))
rows = [r for r in csv.DictReader(path.open(encoding="utf-8")) if r.get("google", "").strip()]
if not rows:
    sys.exit(f"No rows with a 'google' column filled in {path}. Paste Google's translations first.")

router, groups = get_router(), defaultdict(list)
for r in rows:
    groups[(r["src"], r["tgt"])].append(r)
for (src, tgt), items in groups.items():
    outs, _ = translate_many([r["source"] for r in items], src, tgt, router)
    for r, o in zip(items, outs):
        r["ours"] = o

chrf = lambda h, refs: sacrebleu.sentence_chrf(h, [refs]).score
print(f"\n{'Direction':<22}{'n':>3}{'ours':>8}{'Google':>8}{'parity':>9}{'agreement':>11}")
tot_o = tot_g = n_ref = 0
for (src, tgt), items in groups.items():
    ref_items = [r for r in items if r.get("reference", "").strip()]
    o = sum(chrf(r["ours"], r["reference"]) for r in ref_items) / max(len(ref_items), 1)
    g = sum(chrf(r["google"], r["reference"]) for r in ref_items) / max(len(ref_items), 1)
    agree = sum(chrf(r["ours"], r["google"]) for r in items) / len(items)
    tot_o += o * len(ref_items); tot_g += g * len(ref_items); n_ref += len(ref_items)
    par = f"{100 * o / g:.0f}%" if ref_items and g else "–"
    print(f"{src + ' → ' + tgt:<22}{len(items):>3}{o if ref_items else 0:>8.1f}{g if ref_items else 0:>8.1f}{par:>9}{agree:>11.1f}")
if n_ref:
    print(f"\nOverall parity with Google: {100 * tot_o / tot_g:.0f}%  (target: 80% or more)")
print("agreement = how similar our output is to Google's (100 = identical wording)\n")

out = path.with_name(path.stem + "_results.csv")
with out.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["src", "tgt", "source", "reference", "google", "ours"])
    w.writeheader()
    w.writerows({k: r.get(k, "") for k in w.fieldnames} for r in rows)
print(f"Side-by-side output: {out}")
