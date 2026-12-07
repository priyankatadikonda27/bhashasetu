"""BhashaSetu vs Google Translate — all 12 Indian languages, one verdict each.

No human references exist for these 220 rows, so we measure AGREEMENT: chrF between our output
and Google's (100 = identical). Telugu and Hindi are the yardstick: their quality is already
proven equal to Google (96-109% parity with references), so their agreement level = "Google-level".
Each language is scored relative to that baseline.

    python eval/compare_all_languages.py                       # all languages
    python eval/compare_all_languages.py --only ben_Beng,mar_Deva,ory_Orya
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sacrebleu  # noqa: E402

from app.languages import get as lang  # noqa: E402
from app.main import get_router, translate_many  # noqa: E402

BASELINE = ("tel_Telu", "hin_Deva")

path = Path(__file__).with_name("google_compare_all.csv")
rows = list(csv.DictReader(path.open(encoding="utf-8")))
if "--only" in sys.argv:  # e.g. --only ben_Beng,mar_Deva (baseline always included)
    keep = set(sys.argv[sys.argv.index("--only") + 1].split(",")) | set(BASELINE)
    rows = [r for r in rows if r["tgt"] in keep]

groups = defaultdict(list)
for r in rows:
    groups[r["tgt"]].append(r)

router, agree, failed = get_router(), {}, {}
chrf = lambda h, g: sacrebleu.sentence_chrf(h, [g]).score
for i, (tgt, items) in enumerate(groups.items(), 1):
    print(f"[{i}/{len(groups)}] {tgt} ...", flush=True)
    try:
        outs, _ = translate_many([r["source"] for r in items], "eng_Latn", tgt, router)
    except Exception as e:  # model not downloaded / no access — report, don't crash
        failed[tgt] = str(e)[:80]
        continue
    for r, o in zip(items, outs):
        r["ours"], r["score"] = o, chrf(o, r["google"])
    agree[tgt] = sum(r["score"] for r in items) / len(items)

base = [agree[t] for t in BASELINE if t in agree]
base = sum(base) / len(base) if base else None


def name(code):
    try:
        return lang(code).name
    except Exception:
        return code


def verdict(rel):
    return "Google-level" if rel >= 90 else "close to Google" if rel >= 75 else "check manually"


print(f"\n{'Language':<14}{'agreement':>10}{'vs baseline':>13}  verdict")
print("-" * 55)
for tgt in sorted(agree, key=lambda t: -agree[t]):
    rel = 100 * agree[tgt] / base if base else 0
    tag = " (baseline)" if tgt in BASELINE else ""
    print(f"{name(tgt):<14}{agree[tgt]:>10.1f}{rel:>12.0f}%  {verdict(rel)}{tag}")
for tgt, err in failed.items():
    print(f"{name(tgt):<14}{'—':>10}{'—':>13}  skipped: {err}")

if base:
    ok = sum(100 * a / base >= 75 for a in agree.values())
    print(f"\n{ok}/{len(agree)} languages at or close to Google level (baseline agreement {base:.1f})")
print("Low agreement can also mean different-but-correct wording (synonyms, polite vs casual).")
print("Read the weakest sentences below before deciding a language is worse.\n")

for tgt in sorted(agree, key=agree.get)[:5]:
    worst = sorted(groups[tgt], key=lambda r: r["score"])[:2]
    print(f"— {name(tgt)} (weakest 2)")
    for r in worst:
        print(f"   EN : {r['source']}\n   G  : {r['google']}\n   US : {r['ours']}  [{r['score']:.0f}]")

out = path.with_name("google_compare_all_results.csv")
with out.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["tgt", "source", "google", "ours", "score"])
    w.writeheader()
    w.writerows({k: (f"{r[k]:.1f}" if k == "score" else r.get(k, "")) for k in w.fieldnames}
                for r in rows if "ours" in r)
print(f"\nSide-by-side for every sentence: {out}")
