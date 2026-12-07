"""Text-to-speech with Meta's MMS-TTS (VITS models, one per language).
Some models were trained on romanized text, so we romanize with uroman when needed."""

import io
import re
import threading
import wave

import numpy as np

MMS_MODELS = {
    "eng_Latn": "facebook/mms-tts-eng",
    "hin_Deva": "facebook/mms-tts-hin",
    "ben_Beng": "facebook/mms-tts-ben",
    "tel_Telu": "facebook/mms-tts-tel",
    "mar_Deva": "facebook/mms-tts-mar",
    "tam_Taml": "facebook/mms-tts-tam",
    "urd_Arab": "facebook/mms-tts-urd-script_arabic",
    "guj_Gujr": "facebook/mms-tts-guj",
    "kan_Knda": "facebook/mms-tts-kan",
    "mal_Mlym": "facebook/mms-tts-mal",
    "ory_Orya": "facebook/mms-tts-ory",
    "pan_Guru": "facebook/mms-tts-pan",
    "asm_Beng": "facebook/mms-tts-asm",
}


def to_wav(samples: np.ndarray, rate: int) -> bytes:
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class MMSTTS:
    name = "mms-tts"

    def __init__(self):
        self._cache: dict[str, tuple] = {}
        self._lock = threading.Lock()
        self._run = threading.Lock()
        self._uroman = None

    def supports(self, lang: str) -> bool:
        return lang in MMS_MODELS

    def _load(self, lang: str):
        with self._lock:
            if lang not in self._cache:
                from transformers import AutoTokenizer, VitsModel
                name = MMS_MODELS[lang]
                tok = AutoTokenizer.from_pretrained(name)
                model = VitsModel.from_pretrained(name).eval()
                self._cache[lang] = (tok, model)
        return self._cache[lang]

    def _romanize(self, text: str) -> str:
        if self._uroman is None:
            import uroman as ur
            self._uroman = ur.Uroman()
        return self._uroman.romanize_string(text)

    @staticmethod
    def _chunks(text: str, size: int = 220) -> list[str]:
        """VITS quality drops (and memory grows) on very long inputs: speak sentence by sentence."""
        out, cur = [], ""
        for part in re.split(r"(?<=[.!?।॥,;:\n])\s+", text.strip()):
            if cur and len(cur) + len(part) > size:
                out.append(cur)
                cur = ""
            cur = f"{cur} {part}".strip()
            while len(cur) > size * 1.5:  # one giant sentence without punctuation
                cut = cur.rfind(" ", 0, size) if cur.rfind(" ", 0, size) > 0 else size
                out.append(cur[:cut])
                cur = cur[cut:].strip()
        if cur:
            out.append(cur)
        return out

    def synthesize(self, text: str, lang: str) -> bytes:
        import torch
        tok, model = self._load(lang)
        rate = model.config.sampling_rate
        gap = np.zeros(int(rate * 0.18), dtype=np.float32)
        pieces = []
        with self._run, torch.inference_mode():
            for chunk in self._chunks(text):
                if getattr(tok, "is_uroman", False):
                    chunk = self._romanize(chunk)
                inputs = tok(chunk, return_tensors="pt")
                if inputs["input_ids"].shape[-1] < 2:  # nothing pronounceable (digits/symbols only)
                    continue
                pieces += [model(**inputs).waveform[0].cpu().numpy(), gap]
        if not pieces:
            return to_wav(np.zeros(int(rate * 0.3), dtype=np.float32), rate)
        return to_wav(np.concatenate(pieces[:-1]), rate)


class SpeechEngine:
    """Clear voice (Indic Parler-TTS) where available, MMS-TTS otherwise or if it fails.
    TTS_ENGINE=mms switches back to the fast MMS voices everywhere."""

    def __init__(self):
        import os
        self.mms = MMSTTS()
        self.parler = None
        if os.getenv("TTS_ENGINE", "parler") == "parler":
            try:
                import parler_tts  # noqa: F401
                from .parler import ParlerTTS
                self.parler = ParlerTTS()
            except ImportError:
                print("[tts] parler-tts not installed; using MMS voices")
        self.last_engine = None

    @property
    def name(self):
        return self.parler.name if self.parler else self.mms.name

    def supports(self, lang: str) -> bool:
        return self.mms.supports(lang) or bool(self.parler and self.parler.supports(lang))

    def synthesize(self, text: str, lang: str, voice: str = "female") -> bytes:
        if self.parler and self.parler.supports(lang):
            try:
                wav = self.parler.synthesize(text, lang, voice)
                self.last_engine = self.parler.name
                return wav
            except Exception as e:
                print(f"[tts] clear voice failed for {lang} ({type(e).__name__}: {e}); using MMS")
        self.last_engine = self.mms.name
        return self.mms.synthesize(text, lang)
