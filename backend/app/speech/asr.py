"""Speech-to-text.

1. Language ID (only when the user picks "Detect"): base Whisper, restricted to our languages.
2. Transcription: a Whisper model fine-tuned on that language when one exists
   (IIT Madras Speech Lab / community fine-tunes) — base Whisper is weak on Indic speech.
   Otherwise base Whisper with the language forced.

Speed: greedy decoding by default (ASR_BEAMS=1), Apple-GPU (MPS) when available,
base model only loaded if actually needed.
"""

import os
import tempfile
import threading

# FLORES code -> Whisper code. Odia is not supported by Whisper.
WHISPER_CODES = {
    "eng_Latn": "en", "hin_Deva": "hi", "ben_Beng": "bn", "tel_Telu": "te",
    "mar_Deva": "mr", "tam_Taml": "ta", "urd_Arab": "ur", "guj_Gujr": "gu",
    "kan_Knda": "kn", "mal_Mlym": "ml", "pan_Guru": "pa", "asm_Beng": "as",
}
FROM_WHISPER = {v: k for k, v in WHISPER_CODES.items()}

from ..config import ASR_BEAMS, BEST

FINETUNED_SMALL = {
    "tel_Telu": "vasista22/whisper-telugu-small",
    "hin_Deva": "vasista22/whisper-hindi-small",
    "tam_Taml": "vasista22/whisper-tamil-small",
    "kan_Knda": "vasista22/whisper-kannada-small",
    "guj_Gujr": "vasista22/whisper-gujarati-small",
    "mal_Mlym": "kavyamanohar/whisper-small-malayalam",
}
# QUALITY=best: Whisper-medium fine-tunes (IIT Madras Speech Lab; Malayalam by thennal)
FINETUNED_MEDIUM = {
    "tel_Telu": "vasista22/whisper-telugu-medium",
    "hin_Deva": "vasista22/whisper-hindi-medium",
    "tam_Taml": "vasista22/whisper-tamil-medium",
    "kan_Knda": "vasista22/whisper-kannada-medium",
    "guj_Gujr": "vasista22/whisper-gujarati-medium",
    "mal_Mlym": "thennal/whisper-medium-ml",
}
FINETUNED = FINETUNED_MEDIUM if BEST else FINETUNED_SMALL

BEAMS = ASR_BEAMS


def _torch_device() -> str:
    try:
        import torch
        if torch.backends.mps.is_available() and os.getenv("ASR_DEVICE", "mps") == "mps":
            return "mps"
    except Exception:
        pass
    return "cpu"


class WhisperASR:
    name = "whisper"

    def __init__(self, size: str | None = None):
        self.size = size or os.getenv("WHISPER_MODEL", "small")
        self._base = None
        self._ft: dict[str, tuple] = {}
        self._lock = threading.Lock()
        self._run = threading.Lock()
        self.device = _torch_device()

    def supports(self, lang: str) -> bool:
        return lang == "auto" or lang in WHISPER_CODES

    # ---------- loading ----------
    @property
    def base(self):
        with self._lock:
            if self._base is None:
                from faster_whisper import WhisperModel
                self._base = WhisperModel(self.size, device="cpu", compute_type="int8")
        return self._base

    def _finetuned(self, lang: str):
        """Fine-tuned checkpoints ship an outdated generation config, so we borrow the
        official whisper-small one (same vocabulary)."""
        with self._lock:
            if lang not in self._ft:
                from transformers import (GenerationConfig, WhisperForConditionalGeneration,
                                          WhisperProcessor)
                name = FINETUNED[lang]
                try:
                    processor = WhisperProcessor.from_pretrained(name)
                    model = WhisperForConditionalGeneration.from_pretrained(name).eval()
                except Exception as e:  # large model unavailable -> fast one
                    if name == FINETUNED_SMALL[lang]:
                        raise
                    print(f"[asr] couldn't load {name} ({e}); using {FINETUNED_SMALL[lang]}")
                    name = FINETUNED_SMALL[lang]
                    processor = WhisperProcessor.from_pretrained(name)
                    model = WhisperForConditionalGeneration.from_pretrained(name).eval()
                base = "openai/whisper-medium" if "medium" in name else "openai/whisper-small"
                model.generation_config = GenerationConfig.from_pretrained(base)
                model.config.forced_decoder_ids = None
                model.name_or_path_used = name
                try:
                    model = model.to(self.device)
                except Exception:
                    self.device = "cpu"
                self._ft[lang] = (processor, model)
        return self._ft[lang]

    def warmup(self, lang: str = "tel_Telu") -> None:
        import numpy as np
        if lang in FINETUNED:
            with self._run:
                self._ft_transcribe(np.zeros(16000, dtype=np.float32), lang, None)

    # ---------- helpers ----------
    @staticmethod
    def _decode(audio: bytes):
        from faster_whisper import decode_audio
        with tempfile.NamedTemporaryFile(suffix=".audio") as f:
            f.write(audio)
            f.flush()
            return decode_audio(f.name, sampling_rate=16000)

    def _detect(self, wav) -> tuple[str, float]:
        _, _, probs = self.base.detect_language(wav)
        ours = [(FROM_WHISPER[c], p) for c, p in probs if c in FROM_WHISPER]
        code, p = max(ours, key=lambda x: x[1])
        return code, round(p, 2)

    def _ft_transcribe(self, wav, lang: str, hints: str | None) -> str:
        import torch
        processor, model = self._finetuned(lang)
        feats = processor(wav[: 16000 * 30], sampling_rate=16000,
                          return_tensors="pt").input_features.to(self.device)
        kwargs = dict(language=WHISPER_CODES[lang], task="transcribe", num_beams=BEAMS, max_new_tokens=200)
        if hints:
            kwargs["prompt_ids"] = torch.tensor(processor.get_prompt_ids(hints)).to(self.device)
        with torch.inference_mode():
            try:
                ids = model.generate(feats, **kwargs)
            except RuntimeError as e:  # MPS op missing -> CPU
                if self.device == "cpu":
                    raise
                print(f"[asr] {self.device} failed ({e}); using CPU")
                self.device = "cpu"
                model.to("cpu")
                return self._ft_transcribe(wav, lang, hints)
        text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        if hints and text.startswith(hints.strip()):  # some versions echo the prompt
            text = text[len(hints.strip()):].strip()
        return text

    def _base_transcribe(self, wav, lang: str, hints: str | None) -> str:
        segments, _ = self.base.transcribe(wav, language=WHISPER_CODES[lang], beam_size=max(BEAMS, 1),
                                           vad_filter=True, initial_prompt=hints or None)
        return " ".join(s.text.strip() for s in segments).strip()

    # ---------- main ----------
    def transcribe(self, audio: bytes, lang: str = "auto", hints: str | None = None) -> dict:
        try:
            wav = self._decode(audio)
        except Exception as e:
            raise ValueError("Couldn't read that recording. Please record again.") from e
        if len(wav) < 16000 * 0.3:
            raise ValueError("The recording is too short. Hold the mic a little longer.")
        with self._run:
            return self._transcribe(wav, lang, hints)

    def _transcribe(self, wav, lang: str, hints: str | None) -> dict:
        confidence = 1.0
        if lang == "auto":
            lang, confidence = self._detect(wav)

        model = "base"
        if lang in FINETUNED:
            try:
                text = self._ft_transcribe(wav, lang, hints)
                model = getattr(self._ft[lang][1], "name_or_path_used", FINETUNED[lang])
            except Exception as e:
                print(f"[asr] fine-tuned model failed for {lang}: {e}")
                text = self._base_transcribe(wav, lang, hints)
        else:
            text = self._base_transcribe(wav, lang, hints)

        return {"text": text, "lang": lang, "confidence": confidence, "model": model}
