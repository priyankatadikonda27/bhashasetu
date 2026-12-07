"""Score the translator against reference translations (BLEU + chrF).

    python eval/evaluate_translation.py                 # uses eval/testset.csv
    python eval/evaluate_translation.py my_set.csv      # columns: src,tgt,source,reference

chrF is the better metric for Indian languages (works on characters, so it is fair
to rich word forms). Add more rows — 100+ per direction gives stable numbers.
"""
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sacrebleu  # noqa: E402

from app.main import get_router, translate_many  # noqa: E402

path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("testset.csv"))
rows = list(csv.DictReader(path.open(encoding="utf-8")))
router = get_router()

by_pair = defaultdict(list)
for r in rows:
    by_pair[(r["src"], r["tgt"])].append(r)

out_rows, summary = [], []
for (src, tgt), items in by_pair.items():
    t0 = time.perf_counter()
    hyps, backend = translate_many([r["source"] for r in items], src, tgt, router)
    secs = time.perf_counter() - t0
    refs = [r["reference"] for r in items]
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
    summary.append((f"{src} -> {tgt}", len(items), bleu, chrf, secs / len(items), backend))
    out_rows += [{**r, "hypothesis": h} for r, h in zip(items, hyps)]

print(f"\n{'Direction':<24}{'n':>4}{'BLEU':>8}{'chrF':>8}{'s/sent':>9}  model")
for d, n, b, c, s, m in summary:
    print(f"{d:<24}{n:>4}{b:>8.1f}{c:>8.1f}{s:>9.2f}  {m}")

out = path.with_name(path.stem + "_results.csv")
with out.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
    w.writeheader()
    w.writerows(out_rows)
print(f"\nPer-sentence output: {out}")
