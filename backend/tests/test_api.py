"""Runs without downloading models: the real translator is swapped for a fake."""

import os

os.environ["PRELOAD"] = "0"

from fastapi.testclient import TestClient

from app.detect import detect
from app.main import app, get_router
from app.translators.base import Translator
from app.translators.router import Router


class FakeTranslator(Translator):
    name = "fake"

    def supports(self, src, tgt):
        return src != tgt

    def translate(self, texts, src, tgt):
        return [f"[{tgt}] {t}" for t in texts]


app.dependency_overrides[get_router] = lambda: Router([FakeTranslator()])
client = TestClient(app)


def test_languages_list():
    codes = {l["code"] for l in client.get("/languages").json()}
    assert {"eng_Latn", "hin_Deva", "tel_Telu", "tam_Taml"} <= codes
    assert len(codes) == 13 and not {"fra_Latn", "jpn_Jpan"} & codes


def test_detect_scripts():
    assert detect("నమస్కారం, ఎలా ఉన్నారు?")["code"] == "tel_Telu"
    assert detect("आप कैसे हैं?")["code"] == "hin_Deva"
    assert detect("வணக்கம்")["code"] == "tam_Taml"
    assert detect("How are you?")["code"] == "eng_Latn"
    assert detect("माझे नाव काळे आहे")["code"] == "mar_Deva"


def test_detect_code_mixed():
    r = detect("నేను office కి late గా వెళ్ళాను")
    assert r["code"] == "tel_Telu" and r["code_mixed"]


def test_translate_auto_detect():
    r = client.post("/translate", json={"text": "నమస్కారం. ఎలా ఉన్నారు?", "tgt": "eng_Latn"}).json()
    assert r["src"] == "tel_Telu"
    assert r["translation"].count("[eng_Latn]") == 2  # split into 2 sentences


def test_translate_unsupported():
    r = client.post("/translate", json={"text": "hi", "src": "eng_Latn", "tgt": "xyz_Latn"})
    assert r.status_code == 400


def test_same_language_passthrough():
    r = client.post("/translate", json={"text": "hello", "src": "eng_Latn", "tgt": "eng_Latn"}).json()
    assert r["translation"] == "hello"


def test_home_page():
    r = client.get("/")
    assert r.status_code == 200 and "BhashaSetu" in r.text


# ---------- speech ----------
import base64

from app.main import get_asr, get_tts
from app.speech.tts import to_wav


class FakeASR:
    def supports(self, lang):
        return lang == "auto" or lang == "tel_Telu"

    def transcribe(self, audio, lang="auto"):
        if audio == b"wrong-script":  # Whisper says Kannada but writes Devanagari
            return {"text": "ना पेरु प्रियांका", "lang": "kan_Knda", "confidence": 0.4}
        return {"text": "నమస్కారం" if audio != b"silence" else "", "lang": "tel_Telu", "confidence": 0.9}


class FakeTTS:
    def supports(self, lang):
        return lang != "ory_Orya"

    def synthesize(self, text, lang, voice="female"):
        import numpy as np
        FakeTTS.last_voice = voice
        return to_wav(np.zeros(1600), 16000)


app.dependency_overrides[get_asr] = lambda: FakeASR()
app.dependency_overrides[get_tts] = lambda: FakeTTS()


def test_languages_speech_flags():
    langs = {l["code"]: l for l in client.get("/languages").json()}
    assert langs["tel_Telu"]["speech_in"] and langs["tel_Telu"]["speech_out"]
    assert not langs["ory_Orya"]["speech_in"]  # Whisper has no Odia


def test_speech_translate():
    r = client.post("/speech/translate", files={"audio": ("a.webm", b"fake-audio", "audio/webm")},
                    data={"src": "auto", "tgt": "hin_Deva"}).json()
    assert r["transcript"] == "నమస్కారం"
    assert r["src"] == "tel_Telu" and r["translation"].startswith("[hin_Deva]")
    assert base64.b64decode(r["audio"])[:4] == b"RIFF"


def test_speech_no_voice_output():
    r = client.post("/speech/translate", files={"audio": ("a.webm", b"x", "audio/webm")},
                    data={"src": "tel_Telu", "tgt": "ory_Orya"}).json()
    assert r["audio"] is None and r["translation"]


def test_speech_silence():
    r = client.post("/speech/translate", files={"audio": ("a.webm", b"silence", "audio/webm")},
                    data={"tgt": "eng_Latn"})
    assert r.status_code == 422


def test_speech_unsupported_input():
    r = client.post("/speech/translate", files={"audio": ("a.webm", b"x", "audio/webm")},
                    data={"src": "ory_Orya", "tgt": "eng_Latn"})
    assert r.status_code == 400


def test_tts_endpoint():
    r = client.post("/tts", json={"text": "hello", "lang": "eng_Latn"})
    assert r.status_code == 200 and r.content[:4] == b"RIFF"


def test_speech_script_mismatch_is_caught():
    r = client.post("/speech/translate", files={"audio": ("a.webm", b"wrong-script", "audio/webm")},
                    data={"src": "auto", "tgt": "eng_Latn"}).json()
    assert r["src"] == "hin_Deva" and r["warning"]


# ---------- my voice ----------
import tempfile
from pathlib import Path

import app.main as M
import app.speech.voice as V

V.VOICES = Path(tempfile.mkdtemp())


class FakeVoice:
    def enroll(self, audio, name="me"):
        if audio == b"short":
            raise ValueError("Only 1.0s of speech heard")
        (V.VOICES / "me.pt").write_bytes(b"x")
        return 12.0

    def convert(self, wav, name="me"):
        return b"RIFF-converted"


M.get_voice = lambda: FakeVoice()


def test_voice_enroll_and_use():
    client.delete("/voice")
    assert client.get("/voice/status").json() == {"enrolled": False, "available": True}
    assert client.post("/voice/enroll", files={"audio": ("v.webm", b"short", "audio/webm")}).status_code == 422
    r = client.post("/voice/enroll", files={"audio": ("v.webm", b"long-recording", "audio/webm")}).json()
    assert r["enrolled"] and client.get("/voice/status").json()["enrolled"]

    r = client.post("/speech/translate", files={"audio": ("a.webm", b"x", "audio/webm")},
                    data={"src": "tel_Telu", "tgt": "eng_Latn", "my_voice": "true"}).json()
    assert r["my_voice"] and base64.b64decode(r["audio"]) == b"RIFF-converted"

    r = client.post("/speech/translate", files={"audio": ("a.webm", b"x", "audio/webm")},
                    data={"src": "tel_Telu", "tgt": "eng_Latn"}).json()
    assert not r["my_voice"]  # off unless asked

    client.delete("/voice")
    r = client.post("/speech/translate", files={"audio": ("a.webm", b"x", "audio/webm")},
                    data={"src": "tel_Telu", "tgt": "eng_Latn", "my_voice": "true"}).json()
    assert not r["my_voice"]  # falls back to standard voice when not enrolled


# ---------- speed, photo, hints ----------
from app.main import _CACHE, get_ocr


class CountingTranslator(FakeTranslator):
    calls = 0

    def translate(self, texts, src, tgt):
        CountingTranslator.calls += len(texts)
        return super().translate(texts, src, tgt)


def test_translation_cache_only_translates_new_sentences():
    _CACHE.clear()
    app.dependency_overrides[get_router] = lambda: Router([CountingTranslator()])
    CountingTranslator.calls = 0
    client.post("/translate", json={"text": "One. Two.", "src": "eng_Latn", "tgt": "tel_Telu"})
    client.post("/translate", json={"text": "One. Two. Three.", "src": "eng_Latn", "tgt": "tel_Telu"})
    assert CountingTranslator.calls == 3
    app.dependency_overrides[get_router] = lambda: Router([FakeTranslator()])


def test_speech_transcribe_step():
    r = client.post("/speech/transcribe", files={"audio": ("a.webm", b"x", "audio/webm")},
                    data={"src": "tel_Telu"}).json()
    assert r["transcript"] == "నమస్కారం" and r["src"] == "tel_Telu" and "asr_ms" in r


def test_hints_are_passed_to_asr():
    seen = {}

    class HintASR(FakeASR):
        def transcribe(self, audio, lang="auto", hints=None):
            seen["hints"] = hints
            return {"text": "నమస్కారం", "lang": "tel_Telu", "confidence": 1.0}

    app.dependency_overrides[get_asr] = lambda: HintASR()
    client.post("/speech/transcribe", files={"audio": ("a.webm", b"x", "audio/webm")},
                data={"src": "tel_Telu", "hints": "Vignan, Guntur\nPriyanka"})
    assert seen["hints"] == "Vignan, Guntur, Priyanka"
    app.dependency_overrides[get_asr] = lambda: FakeASR()


class FakeOCR:
    def supports(self, lang):
        return lang == "tel_Telu"

    def read(self, data, lang):
        return {"width": 10, "height": 10, "original": "x", "clean": "y",
                "blocks": [{"text": "రైల్వే స్టేషన్", "box": [0, 0, 5, 5], "color": "#ffffff"}]}


app.dependency_overrides[get_ocr] = lambda: FakeOCR()


def test_photo_translate():
    r = client.post("/photo/translate", files={"image": ("s.jpg", b"img", "image/jpeg")},
                    data={"src": "tel_Telu", "tgt": "eng_Latn"}).json()
    assert r["blocks"][0]["translation"] == "[eng_Latn] రైల్వే స్టేషన్"


def test_photo_unsupported_language():
    r = client.post("/photo/translate", files={"image": ("s.jpg", b"img", "image/jpeg")},
                    data={"src": "mal_Mlym", "tgt": "eng_Latn"})
    assert r.status_code == 400 and "Malayalam" in r.json()["detail"]


def test_languages_photo_flag():
    langs = {l["code"]: l for l in client.get("/languages").json()}
    assert langs["tel_Telu"]["photo"] and not langs["guj_Gujr"]["photo"]


def test_status_endpoint():
    assert client.get("/status").json()["state"] in {"idle", "loading", "ready"}


# ---------- regressions ----------
def test_line_breaks_survive_translation():
    r = client.post("/translate", json={"text": "Hello.\n\nHow are you?\nFine.", "src": "eng_Latn", "tgt": "tel_Telu"}).json()
    assert r["translation"].split("\n") == ["[tel_Telu] Hello.", "", "[tel_Telu] How are you?", "[tel_Telu] Fine."]


def test_punctuation_only_does_not_crash():
    r = client.post("/translate", json={"text": "...  !!", "src": "eng_Latn", "tgt": "tel_Telu"})
    assert r.status_code == 200 and r.json()["translation"] == "...  !!"


def test_very_long_sentence_is_split_not_truncated():
    from app.main import split_sentences
    long = ", ".join(["the quick brown fox jumps over the lazy dog"] * 20)
    parts = split_sentences(long)
    assert len(parts) > 1 and all(len(p) <= 300 for p in parts)
    assert "".join(parts).replace(" ", "").replace(",", "") == long.replace(" ", "").replace(",", "")


def test_long_text_to_speech_is_accepted():
    r = client.post("/tts", json={"text": "నమస్కారం. " * 300, "lang": "tel_Telu"})
    assert r.status_code == 200


def test_bad_recording_gives_clear_400():
    class BadASR(FakeASR):
        def transcribe(self, audio, lang="auto", hints=None):
            raise ValueError("Couldn't read that recording. Please record again.")
    app.dependency_overrides[get_asr] = lambda: BadASR()
    r = client.post("/speech/transcribe", files={"audio": ("a.webm", b"x", "audio/webm")}, data={"src": "tel_Telu"})
    app.dependency_overrides[get_asr] = lambda: FakeASR()
    assert r.status_code == 400 and "record again" in r.json()["detail"]


def test_bad_photo_gives_clear_400():
    class BadOCR(FakeOCR):
        def read(self, data, lang):
            raise ValueError("That file isn't an image this app can open.")
    app.dependency_overrides[get_ocr] = lambda: BadOCR()
    r = client.post("/photo/translate", files={"image": ("x.txt", b"nope", "text/plain")},
                    data={"src": "tel_Telu", "tgt": "eng_Latn"})
    app.dependency_overrides[get_ocr] = lambda: FakeOCR()
    assert r.status_code == 400 and "image" in r.json()["detail"]


def test_real_image_loader_rejects_non_images():
    import pytest
    from app.vision.ocr import load_image
    with pytest.raises(ValueError):
        load_image(b"definitely not an image")


def test_page_is_never_cached():
    r = client.get("/")
    assert "no-store" in r.headers["cache-control"]


def test_unexpected_errors_return_readable_json():
    from fastapi.testclient import TestClient as TC

    class Boom(FakeTranslator):
        def translate(self, texts, src, tgt):
            raise RuntimeError("model exploded")
    app.dependency_overrides[get_router] = lambda: Router([Boom()])
    _CACHE.clear()
    r = TC(app, raise_server_exceptions=False).post("/translate", json={"text": "hi there", "src": "eng_Latn", "tgt": "tel_Telu"})
    app.dependency_overrides[get_router] = lambda: Router([FakeTranslator()])
    assert r.status_code == 500 and "model exploded" in r.json()["detail"]


def test_detects_shared_script_languages():
    cases = {"Where is the station?": "eng_Latn", "मला चहा हवा आहे": "mar_Deva", "मुझे चाय चाहिए है": "hin_Deva",
             "I saw a dog": "eng_Latn"}
    for text, code in cases.items():
        assert detect(text)["code"] == code, text


def test_tts_chunks_and_skips_unpronounceable(monkeypatch):
    import torch
    from app.speech.tts import MMSTTS

    class Tok:
        is_uroman = False
        def __call__(self, text, return_tensors=None):
            n = sum(c.isalpha() for c in text)
            return {"input_ids": torch.zeros((1, n), dtype=torch.long)}

    class Model:
        class config: sampling_rate = 16000
        def __call__(self, input_ids):
            class O: waveform = torch.ones((1, 160))
            return O()

    t = MMSTTS()
    monkeypatch.setattr(t, "_load", lambda lang: (Tok(), Model()))
    assert t.synthesize("12345 !!", "tel_Telu")[:4] == b"RIFF"          # no crash on digits only
    assert len(t.synthesize("word. " * 200, "eng_Latn")) > 44 + 160 * 2  # many chunks joined


# ---------- clear voice ----------
def test_voice_choice_reaches_engine():
    client.post("/tts", json={"text": "hello", "lang": "eng_Latn", "voice": "male"})
    assert FakeTTS.last_voice == "male"
    client.post("/tts", json={"text": "hello", "lang": "eng_Latn", "voice": "anything-else"})
    assert FakeTTS.last_voice == "female"


def _engine_with(parler_behaviour):
    from app.speech.tts import SpeechEngine
    e = SpeechEngine.__new__(SpeechEngine)

    class P:
        name = "indic-parler-tts"
        def supports(self, lang): return lang in {"tel_Telu", "eng_Latn"}
        def synthesize(self, text, lang, voice="female"): return parler_behaviour(lang, voice)

    class M:
        name = "mms-tts"
        def supports(self, lang): return True
        def synthesize(self, text, lang): return b"MMS"

    e.parler, e.mms, e.last_engine = P(), M(), None
    return e


def test_engine_prefers_clear_voice():
    e = _engine_with(lambda lang, voice: f"PARLER-{voice}".encode())
    assert e.synthesize("x", "tel_Telu", voice="male") == b"PARLER-male" and e.last_engine == "indic-parler-tts"


def test_engine_uses_mms_for_uncovered_languages():
    e = _engine_with(lambda lang, voice: b"PARLER")
    assert e.synthesize("x", "urd_Arab") == b"MMS" and e.last_engine == "mms-tts"


def test_engine_falls_back_when_clear_voice_fails():
    def boom(lang, voice): raise RuntimeError("out of memory")
    e = _engine_with(boom)
    assert e.synthesize("x", "tel_Telu") == b"MMS"


def test_parler_wrapper_chunks_and_normalises(monkeypatch):
    import numpy as np
    from app.speech import parler as P
    t = P.ParlerTTS()

    class Cfg: sampling_rate = 1000
    class Model: config = Cfg()
    calls = []
    monkeypatch.setattr(t, "_load", lambda: Model())
    monkeypatch.setattr(t, "_generate", lambda m, text, spk: (calls.append((text, spk)), np.ones(100) * 3)[1])
    wav = t.synthesize("నమస్కారం. " * 60, "tel_Telu", voice="male")
    assert wav[:4] == b"RIFF" and len(calls) > 1 and all(spk == "Prakash" for _, spk in calls)
    t.synthesize("Hello", "tel_Telu")
    assert calls[-1][1] == "Lalitha"


# ---------- photo reading order ----------
def test_photo_words_are_read_in_order_and_grouped():
    from app.vision.ocr import group_lines
    W = lambda t, x, y, w, h: {"text": t, "box": [x, y, w, h], "conf": .9, "polys": [[[x, y]]]}
    blocks = group_lines([W("రోడ్డు", 260, 96, 120, 40), W("జాగ్రత్త", 100, 104, 140, 40),  # tilted line, 2nd word higher
                          W("పనులు", 90, 152, 150, 40), W("జరుగుతున్నాయి", 250, 148, 200, 40),
                          W("EXIT", 1400, 100, 80, 40)])                                     # unrelated, same row
    assert [b["text"] for b in blocks] == ["జాగ్రత్త రోడ్డు పనులు జరుగుతున్నాయి", "EXIT"]


def test_menu_rows_and_numbers_are_kept_apart():
    from app.vision.ocr import group_lines
    W = lambda t, x, y, w, h: {"text": t, "box": [x, y, w, h], "conf": .9, "polys": [[[x, y]]]}
    # two-column menu: item ... number | item ... number, rows close together
    blocks = group_lines([W("పీత (Crab)", 52, 524, 164, 52), W("159", 502, 538, 70, 32),
                          W("వాల్ నట్స (Walnuts)", 654, 532, 296, 52), W("687", 1242, 540, 72, 32),
                          W("మోసు (Fish)", 55, 607, 402, 40), W("144", 500, 612, 72, 32)])
    assert [b["text"] for b in blocks] == ["పీత (Crab)", "వాల్ నట్స (Walnuts)", "మోసు (Fish)"]


def test_anusvara_misread_as_zero_is_fixed():
    from app.vision.ocr import fix_anusvara
    assert fix_anusvara("రహస్య 0") == "రహస్యం" and fix_anusvara("Room 10") == "Room 10"


def test_bracket_gloss_dedupe():
    from app.main import dedupe_gloss
    assert dedupe_gloss("Crab (Crab)") == "Crab" and dedupe_gloss("Duck meat (Duck Meat)") == "Duck meat"


# ---------- alternatives ----------
class AltTranslator(FakeTranslator):
    def alternatives(self, text, src, tgt, n=4):
        return [f"[{tgt}] {text}", f"alt one: {text}", f"alt two: {text}", f"alt one: {text}"]


def test_alternatives_exclude_main_and_duplicates():
    _CACHE.clear()
    app.dependency_overrides[get_router] = lambda: Router([AltTranslator()])
    r = client.post("/alternatives", json={"text": "Good morning", "src": "eng_Latn", "tgt": "tel_Telu"}).json()
    app.dependency_overrides[get_router] = lambda: Router([FakeTranslator()])
    assert r["alternatives"][0] == "alt one: Good morning" and "[tel_Telu] Good morning" not in r["alternatives"]


def test_alternatives_only_for_single_short_sentences():
    app.dependency_overrides[get_router] = lambda: Router([AltTranslator()])
    r = client.post("/alternatives", json={"text": "One. Two.", "src": "eng_Latn", "tgt": "tel_Telu"}).json()
    app.dependency_overrides[get_router] = lambda: Router([FakeTranslator()])
    assert r["alternatives"] == []


def test_public_demo_turns_off_my_voice(monkeypatch):
    import app.main as m
    monkeypatch.setattr(m, "PUBLIC_DEMO", True)
    assert client.get("/voice/status").json() == {"enrolled": False, "available": False}
    r = client.post("/voice/enroll", files={"audio": ("a.webm", b"x" * 100, "audio/webm")})
    assert r.status_code == 403
    assert m.voice_ready() is False
