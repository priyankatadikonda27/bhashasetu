"""Clear, natural speech with AI4Bharat's Indic Parler-TTS.

One fixed, *recommended* speaker per language (from the model card), a description that asks
for very clear studio audio at a slightly slow pace, and a fixed random seed, so the same
sentence always sounds the same and every language has one consistent voice.
"""

import os
import threading

import numpy as np

REPO = os.getenv("PARLER_MODEL", "ai4bharat/indic-parler-tts")

# (female, male) recommended speakers per language
SPEAKERS = {
    "eng_Latn": ("Mary", "Thoma"),
    "hin_Deva": ("Divya", "Rohit"),
    "tel_Telu": ("Lalitha", "Prakash"),
    "tam_Taml": ("Jaya", "Jaya"),
    "kan_Knda": ("Anu", "Suresh"),
    "mal_Mlym": ("Anjali", "Harish"),
    "mar_Deva": ("Sunita", "Sanjay"),
    "ben_Beng": ("Aditi", "Arjun"),
    "guj_Gujr": ("Neha", "Yash"),
    "asm_Beng": ("Sita", "Amit"),
    "ory_Orya": ("Debjani", "Manas"),
    "pan_Guru": ("Gurpreet", "Divjot"),
}

DESCRIPTION = ("{speaker} speaks at a slightly slow pace with a clear, natural and friendly voice. "
               "The recording is of very high quality, with very clear audio, no background noise, "
               "and the speaker's voice sounds very close up.")


class ParlerTTS:
    name = "indic-parler-tts"

    def __init__(self):
        self._model = None
        self._lock = threading.Lock()
        self._run = threading.Lock()
        self._desc_cache: dict[str, tuple] = {}
        self.device = "cpu"

    def supports(self, lang: str) -> bool:
        return lang in SPEAKERS

    def _load(self):
        with self._lock:
            if self._model is None:
                import torch
                from parler_tts import ParlerTTSForConditionalGeneration
                from transformers import AutoTokenizer
                model = ParlerTTSForConditionalGeneration.from_pretrained(REPO).eval()
                self.tok = AutoTokenizer.from_pretrained(REPO)
                self.desc_tok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
                if torch.backends.mps.is_available() and os.getenv("TTS_DEVICE", "mps") == "mps":
                    try:
                        model = model.to("mps")
                        self.device = "mps"
                    except Exception:
                        self.device = "cpu"
                self._model = model
        return self._model

    def _description(self, speaker: str):
        if speaker not in self._desc_cache:
            d = self.desc_tok(DESCRIPTION.format(speaker=speaker), return_tensors="pt")
            self._desc_cache[speaker] = (d.input_ids, d.attention_mask)
        ids, mask = self._desc_cache[speaker]
        return ids.to(self.device), mask.to(self.device)

    def _generate(self, model, text: str, speaker: str):
        import torch
        ids, mask = self._description(speaker)
        p = self.tok(text, return_tensors="pt").to(self.device)
        torch.manual_seed(0)  # same sentence -> same audio
        out = model.generate(input_ids=ids, attention_mask=mask,
                             prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
        return out.to(torch.float32).cpu().numpy().squeeze()

    def synthesize(self, text: str, lang: str, voice: str = "female") -> bytes:
        import torch
        from .tts import MMSTTS, to_wav
        model = self._load()
        speaker = SPEAKERS[lang][1 if voice == "male" else 0]
        rate = model.config.sampling_rate
        gap = np.zeros(int(rate * 0.25), dtype=np.float32)
        pieces = []
        with self._run, torch.inference_mode():
            for chunk in MMSTTS._chunks(text, size=180):
                try:
                    audio = self._generate(model, chunk, speaker)
                except RuntimeError as e:  # an op missing on the Mac GPU -> CPU
                    if self.device == "cpu":
                        raise
                    print(f"[tts] {self.device} failed ({e}); using CPU")
                    self.device, self._model = "cpu", model.to("cpu")
                    model = self._model
                    self._desc_cache.clear()
                    audio = self._generate(model, chunk, speaker)
                if audio.size:
                    peak = float(np.abs(audio).max()) or 1.0
                    pieces += [audio / peak * 0.9, gap]  # even loudness across chunks
        if not pieces:
            return to_wav(np.zeros(int(rate * 0.3), dtype=np.float32), rate)
        return to_wav(np.concatenate(pieces[:-1]), rate)
