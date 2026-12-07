"""BhashaSetu health check. Run from the backend folder with the venv active:

    python doctor.py          # setup checks (seconds)
    python doctor.py --full   # also runs every model once, end to end (minutes the first time)

Every failed check prints the exact fix.
"""

import importlib
import os
import platform
import shutil
import socket
import sys
import time
import traceback

FULL = "--full" in sys.argv
os.environ["PRELOAD"] = "0"
results = []


def check(name, fix=""):
    def deco(fn):
        t0 = time.perf_counter()
        try:
            detail = fn() or ""
            ok = True
        except Exception as e:
            detail, ok = f"{type(e).__name__}: {str(e)[:300]}", False
            if os.getenv("DOCTOR_TRACE"):
                traceback.print_exc()
        secs = time.perf_counter() - t0
        mark = "✅" if ok else "❌"
        print(f"{mark} {name}" + (f"  ({detail})" if detail else "") + (f"  [{secs:.1f}s]" if secs > 1 else ""))
        if not ok and fix:
            print(f"   ↳ Fix: {fix}")
        results.append(ok)
        return fn
    return deco


print(f"\nBhashaSetu doctor ({'full' if FULL else 'quick'} check)\n")


# ---------------- setup ----------------
@check("Python version", "Recreate the venv with Python 3.11: python3.11 -m venv .venv")
def _():
    v = sys.version_info
    assert (3, 10) <= (v.major, v.minor) <= (3, 12), f"found {platform.python_version()}, need 3.10–3.12"
    return platform.python_version()


@check("Running inside the project's .venv", "Run: source .venv/bin/activate")
def _():
    assert sys.prefix != sys.base_prefix and ".venv" in sys.prefix, sys.prefix
    return sys.prefix


PKGS = {"parler_tts": None, "fastapi": None, "uvicorn": None, "torch": None, "transformers": "<4.47", "IndicTransToolkit": None,
        "faster_whisper": None, "uroman": None, "easyocr": None, "cv2": None, "PIL": None,
        "sacrebleu": None, "multipart": None}
for mod, rule in PKGS.items():
    @check(f"Package {mod}", "Run: python -m pip install -r requirements.txt")
    def _(mod=mod, rule=rule):
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "")
        if mod == "transformers":
            major, minor = (int(x) for x in ver.split(".")[:2])
            assert (major, minor) < (4, 47), f"{ver} is too new for IndicTrans2; run: python -m pip install \"transformers>=4.44,<4.47\""
        return ver


@check("Optional: iPhone (HEIC) photos", "Run: python -m pip install pillow-heif")
def _():
    import pillow_heif  # noqa: F401
    return "supported"


@check("Apple GPU (MPS)", "Not required, just slower. Make sure macOS is up to date.")
def _():
    import torch
    assert torch.backends.mps.is_available(), "not available, will use CPU"
    return "available"


@check("Free disk space", "Free up space: models need about 6 GB (15 GB with QUALITY=best)")
def _():
    free = shutil.disk_usage(os.path.expanduser("~")).free / 1e9
    assert free > 8, f"only {free:.1f} GB free"
    return f"{free:.0f} GB free"


@check("Port 8000 is free", "Another server is running. Stop it with Ctrl+C, or: lsof -ti :8000 | xargs kill -9")
def _():
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", 8000)) != 0, "something is already listening on 8000"
    return "free"


import logging  # noqa: E402

logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
NET = {"ok": False}


@check("Internet connection to huggingface.co", "Check your Wi-Fi. College networks sometimes block it; try a phone hotspot.")
def _():
    with socket.create_connection(("huggingface.co", 443), timeout=6):
        NET["ok"] = True
    return "reachable"


@check("Hugging Face login", "Run: hf auth login   (paste a Read token from huggingface.co/settings/tokens)")
def _():
    assert NET["ok"], "skipped, no connection"
    from huggingface_hub import whoami
    return "logged in as " + whoami()["name"]


from app.config import QUALITY  # noqa: E402
from app.translators.indictrans2 import MODELS  # noqa: E402

GATED = list(MODELS.values()) + ["ai4bharat/indic-parler-tts"]
for repo in GATED:
    @check(f"Access to {repo}", f"Open https://huggingface.co/{repo} while logged in and click 'Agree and access repository'")
    def _(repo=repo):
        assert NET["ok"], "skipped, no connection"
        from huggingface_hub import HfApi
        from huggingface_hub.utils import GatedRepoError
        try:
            HfApi().auth_check(repo)
        except GatedRepoError:
            raise AssertionError("access not granted yet") from None
        return "ok"


@check("App code and tests", "Send the output of: python -m pytest -q")
def _():
    import subprocess
    out = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
    last = (out.stdout.strip().splitlines() or ["no output"])[-1]
    assert out.returncode == 0, last
    return last


# ---------------- end to end ----------------
if FULL:
    print(f"\nRunning every model once (QUALITY={QUALITY}). First run downloads models.\n")
    from app.main import get_asr, get_ocr, get_router, get_tts, run_translation, voice_ready

    state = {}

    @check("Translate English → Telugu")
    def _():
        r = run_translation("Where is the railway station?", "eng_Latn", "tel_Telu", get_router())
        assert any("ఀ" <= c <= "౿" for c in r["translation"]), f"no Telugu in output: {r['translation']}"
        state["te"] = r["translation"]
        return f"{r['translation']}  in {r['ms']} ms"

    @check("Translate Telugu → English")
    def _():
        r = run_translation("నేను రేపు కాలేజీకి వస్తాను", "tel_Telu", "eng_Latn", get_router())
        assert r["translation"].isascii() and len(r["translation"]) > 5, r["translation"]
        return f"{r['translation']}  in {r['ms']} ms"

    @check("Translation speed-up (KV-cache) gives identical output")
    def _():
        t = get_router().pick("eng_Latn", "tel_Telu")
        on = t.self_check("eng_Latn", "tel_Telu")
        return "on (verified)" if on else "off, output differed, using the safe slow path"

    @check("Paragraphs survive translation")
    def _():
        r = run_translation("Good morning.\nHow are you?", "eng_Latn", "hin_Deva", get_router())
        assert r["translation"].count("\n") == 1, repr(r["translation"])
        return "2 lines in, 2 lines out"

    @check("Speak Telugu with the clear voice (Indic Parler-TTS)",
           "Accept the terms at https://huggingface.co/ai4bharat/indic-parler-tts, then run again")
    def _():
        eng = get_tts()
        t0 = time.perf_counter()
        wav = eng.synthesize(state.get("te", "నమస్కారం"), "tel_Telu")
        assert wav[:4] == b"RIFF" and len(wav) > 8000, f"{len(wav)} bytes"
        state["wav"] = wav
        assert eng.last_engine == "indic-parler-tts", f"fell back to {eng.last_engine}; see the [tts] line above"
        return f"{len(wav) // 1000} KB in {time.perf_counter() - t0:.1f}s"

    @check("Hear Telugu (round trip: the spoken sentence back to text)")
    def _():
        r = get_asr().transcribe(state["wav"], "tel_Telu")
        assert any("ఀ" <= c <= "౿" for c in r["text"]), f"got: {r['text']!r}"
        return f"heard '{r['text']}' with {r['model']}"

    @check("Voice clarity test (speech model listens to each voice; lower error = clearer)")
    def _():
        import unicodedata
        from app.speech.asr import WhisperASR  # noqa: F401
        sentence = "దయచేసి క్యూలో నిలబడండి, బస్సు పది నిమిషాల్లో వస్తుంది"

        def cer(h, r):
            h, r = (unicodedata.normalize("NFC", "".join(c for c in x if not unicodedata.category(c).startswith("P"))).replace(" ", "") for x in (h, r))
            prev = list(range(len(r) + 1))
            for i, a in enumerate(h, 1):
                cur = [i]
                for j, b in enumerate(r, 1):
                    cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (a != b)))
                prev = cur
            return prev[-1] / max(len(r), 1)

        eng, out = get_tts(), []
        voices = [("clear voice", lambda: eng.parler.synthesize(sentence, "tel_Telu"))] if eng.parler else []
        voices.append(("basic MMS voice", lambda: eng.mms.synthesize(sentence, "tel_Telu")))
        for label, synth in voices:
            heard = get_asr().transcribe(synth(), "tel_Telu")["text"]
            out.append(f"{label}: {100 * cer(heard, sentence):.0f}% errors")
        return "; ".join(out)

    @check("Read text from a photo (EasyOCR)", "If a font error: the check needs macOS's Kohinoor Telugu font")
    def _():
        import io
        from PIL import Image, ImageDraw, ImageFont
        font = next((f for f in ["/System/Library/Fonts/KohinoorTelugu.ttc",
                                 "/System/Library/Fonts/Supplemental/Telugu MN.ttc"] if os.path.exists(f)), None)
        img = Image.new("RGB", (720, 200), (20, 90, 60))
        ImageDraw.Draw(img).text((40, 50), "రైల్వే స్టేషన్", font=ImageFont.truetype(font, 72) if font else None, fill="white")
        buf = io.BytesIO(); img.save(buf, "PNG")
        page = get_ocr().read(buf.getvalue(), "tel_Telu")
        text = " ".join(b["text"] for b in page["blocks"])
        assert text, "no text found"
        return f"read '{text}'"

    if voice_ready():
        @check("Speak in your voice (OpenVoice converter)")
        def _():
            from app.main import get_voice
            out = get_voice().convert(state["wav"])
            assert out[:4] == b"RIFF"
            return "converted"

ok = sum(results)
print(f"\n{ok}/{len(results)} checks passed.", "Everything looks good." if ok == len(results)
      else "Fix the ❌ items above (top to bottom), then run this again.")
if not FULL and ok == len(results):
    print("Next: python doctor.py --full   (runs every model once)")
sys.exit(0 if ok == len(results) else 1)
