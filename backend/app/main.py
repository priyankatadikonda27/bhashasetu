import base64
import os
import re
import threading
import time
import traceback
import unicodedata
from collections import OrderedDict
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from . import detect as lid
from .config import PUBLIC_DEMO, QUALITY
from .languages import LANGUAGES
from .translators.router import Router

STATIC = Path(__file__).parent / "static"
MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_IMAGE_BYTES = 15 * 1024 * 1024


# ---------- heavy models, loaded on first use (or preloaded at startup) ----------
@lru_cache
def get_router() -> Router:
    from .translators.indictrans2 import IndicTrans2
    return Router([IndicTrans2()])


@lru_cache
def get_asr():
    from .speech.asr import WhisperASR
    return WhisperASR()


@lru_cache
def get_tts():
    from .speech.tts import SpeechEngine
    return SpeechEngine()


@lru_cache
def get_voice():
    from .speech.voice import VoiceCloner
    return VoiceCloner()


@lru_cache
def get_ocr():
    from .vision.ocr import PhotoOCR
    return PhotoOCR()


def voice_ready() -> bool:
    if PUBLIC_DEMO:
        return False
    from .speech.voice import VOICES
    return (VOICES / "me.pt").exists()


# ---------- startup preloading so the first request is fast ----------
WARM = {"state": "idle", "done": [], "current": None, "quality": QUALITY}


def _warmup():
    lang = os.getenv("PRELOAD_LANG", "tel_Telu")
    def check_translator():
        t = get_router().pick("eng_Latn", lang)
        if hasattr(t, "self_check"):
            t.self_check("eng_Latn", lang)
        else:
            t.translate(["Hello"], "eng_Latn", lang)

    steps = [
        ("Translator (English → Indian)", check_translator),
        ("Translator (Indian → English)", lambda: get_router().pick(lang, "eng_Latn").translate(["నమస్కారం"], lang, "eng_Latn")),
        ("Speech recognition", lambda: get_asr().warmup(lang)),
        ("Clear voice", lambda: [get_tts().synthesize("Ready.", l) for l in ("eng_Latn", lang)]),
    ]
    if voice_ready():
        steps.append(("Your voice", lambda: get_voice()))
    WARM["state"] = "loading"
    for label, fn in steps:
        WARM["current"] = label
        try:
            fn()
            WARM["done"].append(label)
        except Exception as e:
            print(f"[preload] {label} failed: {e}")
    WARM["state"], WARM["current"] = "ready", None
    print("[preload] models ready")


@asynccontextmanager
async def lifespan(_app):
    if os.getenv("PRELOAD", "1") != "0":
        threading.Thread(target=_warmup, daemon=True).start()
    yield


app = FastAPI(title="BhashaSetu API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(Exception)
async def unexpected_error(_request: Request, exc: Exception):
    """Anything unforeseen: log the full traceback, return a readable message to the page."""
    traceback.print_exc()
    return JSONResponse(status_code=500, content={
        "detail": f"Something went wrong on the server ({type(exc).__name__}: {str(exc)[:160]}). "
                  "Check the terminal for details."})


# ---------- schemas ----------
class TranslateIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    src: str = "auto"
    tgt: str


class DetectIn(BaseModel):
    text: str = Field(..., min_length=1)


class TTSIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    lang: str
    my_voice: bool = False
    voice: str = "female"


# ---------- core ----------
_CACHE: "OrderedDict[tuple, str]" = OrderedDict()
_CACHE_MAX = 3000


MAX_SEG = 300  # characters; IndicTrans2 truncates around 256 tokens


def split_sentences(text: str) -> list[str]:
    """Sentences of one line. Very long sentences are cut at commas/semicolons so the
    model never silently truncates them."""
    out = []
    for part in re.split(r"(?<=[.!?।॥])\s+", text.strip()):
        part = part.strip()
        while len(part) > MAX_SEG:
            cut = max(part.rfind(c, 0, MAX_SEG) for c in ",;:")
            cut = cut + 1 if cut > MAX_SEG // 3 else part.rfind(" ", 0, MAX_SEG)
            cut = cut if cut > 0 else MAX_SEG
            out.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            out.append(part)
    return out


def has_words(text: str) -> bool:
    return any(c.isalpha() or c.isdigit() or unicodedata.category(c).startswith("M") for c in text)


def translate_many(texts: list[str], src: str, tgt: str, router: Router) -> tuple[list[str], str]:
    """Translate a batch, reusing cached sentences (makes translate-as-you-type cheap)."""
    backend = router.pick(src, tgt)
    if not texts:
        return [], backend.name
    missing = [t for t in dict.fromkeys(texts) if (t, src, tgt) not in _CACHE]
    if missing:
        for t, out in zip(missing, backend.translate(missing, src, tgt)):
            _CACHE[(t, src, tgt)] = out
            if len(_CACHE) > _CACHE_MAX:
                _CACHE.popitem(last=False)
    return [_CACHE[(t, src, tgt)] for t in texts], backend.name


def run_translation(text: str, src: str, tgt: str, router: Router) -> dict:
    detected = lid.detect(text) if src == "auto" else None
    src = detected["code"] if detected else src

    for code in (src, tgt):
        if code not in LANGUAGES:
            raise HTTPException(400, f"Unsupported language: {code}")
    if src == tgt:
        return {"translation": text, "src": src, "tgt": tgt, "detected": detected, "backend": "none", "ms": 0}

    t0 = time.perf_counter()
    # Translate line by line so paragraphs and line breaks survive
    lines = text.strip().split("\n")
    segs = [split_sentences(line) if has_words(line) else [] for line in lines]
    flat = [s for seg in segs for s in seg]
    backend = "none"
    if flat:
        try:
            outs, backend = translate_many(flat, src, tgt, router)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
    it = iter(outs if flat else [])
    result = "\n".join(" ".join(next(it) for _ in seg) if seg else line.strip()
                       for line, seg in zip(lines, segs))
    return {
        "translation": result, "src": src, "tgt": tgt, "detected": detected,
        "backend": backend, "ms": round((time.perf_counter() - t0) * 1000),
    }


def speak(text: str, lang: str, engine, my_voice: bool, voice: str = "female") -> tuple[bytes, bool]:
    """Clear voice (or MMS), optionally converted to the user's voice. Returns (wav, used_my_voice)."""
    voice = "male" if voice == "male" else "female"
    wav = engine.synthesize(text, lang, voice=voice)
    if my_voice and voice_ready():
        try:
            return get_voice().convert(wav), True
        except Exception as e:
            print(f"[voice] conversion failed, using standard voice: {e}")
    return wav, False


def dedupe_gloss(text: str) -> str:
    """Menus/signs often print the English name in brackets: 'పీత (Crab)' -> 'Crab (Crab)' -> 'Crab'."""
    return re.sub(r"(?i)\b([^()]{2,40}?)\s*\(\s*\1\s*\)", r"\1", text).strip()


def clean_hints(hints: str) -> str | None:
    words = [w.strip() for w in re.split(r"[,\n]", hints or "") if w.strip()]
    return ", ".join(words[:40]) or None


def transcribe_checked(data: bytes, src: str, hints: str, asr) -> dict:
    if not data:
        raise HTTPException(400, "Empty audio")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Recording too long")
    if not asr.supports(src):
        raise HTTPException(400, f"Speech input not supported for {src}")

    t0 = time.perf_counter()
    h = clean_hints(hints)
    try:
        heard = asr.transcribe(data, src, h) if h else asr.transcribe(data, src)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    if not heard["text"]:
        raise HTTPException(422, "Couldn't hear any speech. Try again, closer to the mic.")

    # Trust the script actually written: if Whisper said "Kannada" but wrote Devanagari,
    # translating it as Kannada gives garbage.
    lang = heard["lang"] or "auto"
    script_lang = lid.detect(heard["text"])["code"]
    warning = None
    if lang in LANGUAGES and LANGUAGES[lang].script != LANGUAGES[script_lang].script:
        warning = (f"Speech was recognised as {LANGUAGES[lang].name} but written in "
                   f"{LANGUAGES[script_lang].script} script — choose your language under 'I speak' for better results.")
        lang = script_lang
    return {"transcript": heard["text"], "src": lang, "asr_confidence": heard["confidence"],
            "asr_model": heard.get("model"), "warning": warning,
            "asr_ms": round((time.perf_counter() - t0) * 1000)}


# ---------- routes ----------
NO_CACHE = {"Cache-Control": "no-store, max-age=0"}


@app.get("/", include_in_schema=False)
def home():
    # no-store: the browser always shows the latest version of the page
    return FileResponse(STATIC / "index.html", headers=NO_CACHE)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/status")
def status():
    return WARM


@app.get("/languages")
def languages():
    from .speech.asr import WHISPER_CODES
    from .speech.tts import MMS_MODELS
    from .vision.ocr import OCR_CODES
    return [{**vars(l), "speech_in": l.code in WHISPER_CODES, "speech_out": l.code in MMS_MODELS,
             "photo": l.code in OCR_CODES} for l in LANGUAGES.values()]


@app.post("/detect")
def detect(body: DetectIn):
    return lid.detect(body.text)


@app.post("/translate")
def translate(body: TranslateIn, router: Router = Depends(get_router)):
    return run_translation(body.text, body.src, body.tgt, router)


@app.post("/alternatives")
def alternatives(body: TranslateIn, router: Router = Depends(get_router)):
    """Other ways to say a short sentence (top beams of the model)."""
    text = body.text.strip()
    src = lid.detect(text)["code"] if body.src == "auto" else body.src
    if src not in LANGUAGES or body.tgt not in LANGUAGES or src == body.tgt:
        return {"alternatives": []}
    if len(text) > 200 or len(split_sentences(text)) > 1 or "\n" in text:
        return {"alternatives": []}  # only for single short sentences
    try:
        backend = router.pick(src, body.tgt)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    if not hasattr(backend, "alternatives"):
        return {"alternatives": []}
    main = translate_many([text], src, body.tgt, router)[0][0]
    alts = [a for a in backend.alternatives(text, src, body.tgt) if a != main]
    return {"alternatives": alts[:3]}


@app.post("/tts", response_class=Response)
def tts(body: TTSIn, engine=Depends(get_tts)):
    if not engine.supports(body.lang):
        raise HTTPException(400, f"No voice for {body.lang}")
    wav, used = speak(body.text, body.lang, engine, body.my_voice, body.voice)
    return Response(wav, media_type="audio/wav", headers={
        "X-My-Voice": str(used).lower(), "X-Voice-Engine": str(getattr(engine, "last_engine", "") or "")})


# ---------- speech ----------
@app.post("/speech/transcribe")
async def speech_transcribe(audio: UploadFile = File(...), src: str = Form("auto"),
                            hints: str = Form(""), asr=Depends(get_asr)):
    """Step 1 of the fast voice flow: the UI shows the transcript immediately,
    then calls /translate and /tts."""
    return transcribe_checked(await audio.read(), src, hints, asr)


@app.post("/speech/translate")
async def speech_translate(
    audio: UploadFile = File(...), src: str = Form("auto"), tgt: str = Form(...),
    my_voice: bool = Form(False), hints: str = Form(""), voice: str = Form("female"),
    router: Router = Depends(get_router), asr=Depends(get_asr), tts_engine=Depends(get_tts),
):
    """All-in-one version (handy for scripts and the API docs)."""
    t0 = time.perf_counter()
    heard = transcribe_checked(await audio.read(), src, hints, asr)
    result = run_translation(heard["transcript"], heard["src"], tgt, router)

    audio_b64, used_my_voice = None, False
    if tts_engine.supports(tgt):
        wav, used_my_voice = speak(result["translation"], tgt, tts_engine, my_voice, voice)
        audio_b64 = base64.b64encode(wav).decode()

    return {**heard, **result, "audio": audio_b64, "my_voice": used_my_voice,
            "total_ms": round((time.perf_counter() - t0) * 1000)}


# ---------- my voice ----------
@app.get("/voice/status")
def voice_status():
    return {"enrolled": voice_ready() and not PUBLIC_DEMO, "available": not PUBLIC_DEMO}


@app.post("/voice/enroll")
async def voice_enroll(audio: UploadFile = File(...)):
    if PUBLIC_DEMO:
        raise HTTPException(403, "My voice is turned off on the public website")
    data = await audio.read()
    if not data or len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(400, "Recording is empty or too long")
    try:
        seconds = get_voice().enroll(data)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    return {"enrolled": True, "seconds": seconds}


@app.delete("/voice")
def voice_forget():
    from .speech.voice import VOICES
    (VOICES / "me.pt").unlink(missing_ok=True)
    return {"enrolled": False}


# ---------- photo ----------
@app.post("/photo/translate")
async def photo_translate(image: UploadFile = File(...), src: str = Form(...), tgt: str = Form(...),
                          router: Router = Depends(get_router), ocr=Depends(get_ocr)):
    data = await image.read()
    if not data:
        raise HTTPException(400, "Empty image")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image too large (max 15 MB)")
    if not ocr.supports(src):
        name = LANGUAGES[src].name if src in LANGUAGES else src
        raise HTTPException(400, f"Reading text from photos isn't available for {name} yet")
    if tgt not in LANGUAGES:
        raise HTTPException(400, f"Unsupported language: {tgt}")

    t0 = time.perf_counter()
    try:
        page = ocr.read(data, src)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    ocr_ms = round((time.perf_counter() - t0) * 1000)

    # Signs often mix languages (e.g. a Telugu line plus an English line): use each
    # block's own script when it differs from the chosen language's script.
    groups: dict[str, list[dict]] = {}
    for b in page["blocks"]:
        guess = lid.detect(b["text"])["code"]
        # 'పీత (Crab)': a short Telugu word with an English gloss is still a Telugu row
        keep = LANGUAGES[guess].script == LANGUAGES[src].script or lid.contains_script(b["text"], src)
        lang = src if keep else guess
        b["src"] = lang
        groups.setdefault(lang, []).append(b)
    for lang, blocks in groups.items():
        texts = [b["text"] for b in blocks]
        if lang == tgt:
            outs = texts
        else:
            try:
                outs, _ = translate_many(texts, lang, tgt, router)
            except ValueError as e:
                raise HTTPException(400, str(e)) from None
        for b, t in zip(blocks, outs):
            b["translation"] = dedupe_gloss(t)
    return {**page, "src": src, "tgt": tgt, "ocr_ms": ocr_ms,
            "total_ms": round((time.perf_counter() - t0) * 1000)}
