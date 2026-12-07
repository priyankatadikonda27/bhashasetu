"""Compare base Whisper vs the fine-tuned model on your own recordings (WER / CER).

1. Put audio files in eval/recordings/ (any format the browser or phone makes).
2. Create eval/recordings/transcripts.csv with columns: file,lang,text
   e.g.  priyanka_01.m4a,tel_Telu,నా పేరు ప్రియాంక నేను బీటెక్ చదువుతున్నాను
3. python eval/evaluate_speech.py

WER = word error rate, CER = character error rate (lower is better).
"""
import csv
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.speech.asr import FINETUNED, WhisperASR  # noqa: E402

DIR = Path(__file__).with_name("recordings")


def edits(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def norm(t: str) -> str:
    """Drop punctuation only (keeps Indic vowel signs, which regex \\w would strip)."""
    t = "".join(" " if unicodedata.category(c).startswith("P") else c for c in t)
    return " ".join(t.lower().split())


rows = list(csv.DictReader((DIR / "transcripts.csv").open(encoding="utf-8")))
asr = WhisperASR()
totals = {"base": [0, 0, 0, 0], "fine-tuned": [0, 0, 0, 0]}  # word errs, words, char errs, chars

for r in rows:
    wav = asr._decode((DIR / r["file"]).read_bytes())
    ref = norm(r["text"])
    outs = {"base": asr._base_transcribe(wav, r["lang"], None)}
    if r["lang"] in FINETUNED:
        outs["fine-tuned"] = asr._ft_transcribe(wav, r["lang"], None)
    print(f"\n{r['file']}\n  reference : {r['text']}")
    for k, hyp in outs.items():
        h = norm(hyp)
        t = totals[k]
        t[0] += edits(ref.split(), h.split()); t[1] += len(ref.split())
        t[2] += edits(list(ref.replace(" ", "")), list(h.replace(" ", ""))); t[3] += len(ref.replace(" ", ""))
        print(f"  {k:<10}: {hyp}")

print(f"\n{'Model':<12}{'WER %':>8}{'CER %':>8}")
for k, (we, w, ce, c) in totals.items():
    if w:
        print(f"{k:<12}{100 * we / w:>8.1f}{100 * ce / max(c, 1):>8.1f}")
