"""IndicTrans2 (AI4Bharat) — three distilled models, lazy-loaded per direction.

Speed: KV-cache on (falls back to off if this transformers version breaks it),
beam size from TRANSLATE_BEAMS (default 3).
"""

import contextlib
import json
import os
import threading
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from IndicTransToolkit.processor import IndicProcessor
except ImportError:  # older toolkit versions
    from IndicTransToolkit import IndicProcessor

from ..languages import LANGUAGES
from . import formality
from .base import Translator

from ..config import BEST, TRANSLATE_BEAMS

MODELS_FAST = {
    "en-indic": "ai4bharat/indictrans2-en-indic-dist-200M",
    "indic-en": "ai4bharat/indictrans2-indic-en-dist-200M",
    "indic-indic": "ai4bharat/indictrans2-indic-indic-dist-320M",
}
MODELS_BEST = {  # QUALITY=best (gated too: accept the terms on each model page)
    "en-indic": "ai4bharat/indictrans2-en-indic-1B",
    "indic-en": "ai4bharat/indictrans2-indic-en-1B",
    "indic-indic": "ai4bharat/indictrans2-indic-indic-1B",
}
MODELS = MODELS_BEST if BEST else MODELS_FAST

# Our own fine-tuned LoRA adapters (backend/finetune/). Used only for their target language
# and only on the base model they were trained on. FINETUNED=off compares against the original.
FINETUNE_DIR = Path(__file__).resolve().parents[2] / "finetune"
FINETUNED = os.getenv("FINETUNED", "on").lower() != "off"


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class IndicTrans2(Translator):
    name = "indictrans2"

    def __init__(self, num_beams: int | None = None, max_length: int = 256):
        self.device = _device()
        self.num_beams = num_beams or TRANSLATE_BEAMS
        self.use_cache = True
        self.max_length = max_length
        self.processor = IndicProcessor(inference=True)
        self._cache: dict[str, tuple] = {}
        self._adapted: dict[str, set] = {}  # direction -> target languages with our adapter
        self._lock = threading.Lock()
        self._run = threading.Lock()  # one generation at a time (MPS is not thread-safe)

    @staticmethod
    def _direction(src: str, tgt: str) -> str:
        s = "en" if src == "eng_Latn" else "indic"
        t = "en" if tgt == "eng_Latn" else "indic"
        return f"{s}-{t}"

    def supports(self, src: str, tgt: str) -> bool:
        ok = {"indic", "english"}
        return (src != tgt and src in LANGUAGES and tgt in LANGUAGES
                and LANGUAGES[src].group in ok and LANGUAGES[tgt].group in ok)

    def _load(self, direction: str):
        with self._lock:
            if direction not in self._cache:
                name = MODELS[direction]
                try:
                    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
                    model = AutoModelForSeq2SeqLM.from_pretrained(name, trust_remote_code=True)
                except Exception as e:
                    if name == MODELS_FAST[direction]:
                        raise
                    print(f"[translate] couldn't load {name} ({e}); using {MODELS_FAST[direction]}")
                    name = MODELS_FAST[direction]
                    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
                    model = AutoModelForSeq2SeqLM.from_pretrained(name, trust_remote_code=True)
                print(f"[translate] loaded {name}")
                model = self._attach_adapters(model, name, direction)
                self._cache[direction] = (tok, model.to(self.device).eval())
        return self._cache[direction]

    def _attach_adapters(self, model, name: str, direction: str):
        if not FINETUNED or direction != "en-indic":
            return model
        for d in sorted(FINETUNE_DIR.glob("adapter-*")):
            try:
                cfg = json.loads((d / "adapter_config.json").read_text())
                if cfg.get("base_model_name_or_path") != name:
                    continue  # trained on a different size (e.g. QUALITY=best uses 1B)
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, str(d))
                self._adapted[direction] = {d.name.removeprefix("adapter-")}
                print(f"[translate] fine-tuned adapter loaded for {d.name.removeprefix('adapter-')}")
                break  # one adapter per model
            except Exception as e:
                print(f"[translate] skipped adapter {d.name} ({type(e).__name__}: {e})")
        return model

    def _adapter(self, model, direction: str, tgt: str):
        """Use our adapter only for the language it was trained on."""
        if hasattr(model, "disable_adapter") and tgt not in self._adapted.get(direction, ()):
            return model.disable_adapter()
        return contextlib.nullcontext()

    def self_check(self, src: str = "eng_Latn", tgt: str = "tel_Telu") -> bool:
        """The KV-cache speeds generation up ~2-3x, but some transformers versions break it
        silently for IndicTrans2. Compare against the slow path once; keep it only if identical."""
        sample = ["The train to Guntur leaves from platform two at half past nine."]
        self.use_cache = True
        fast = self.translate(sample, src, tgt)
        if not self.use_cache:  # the fast path raised and already switched itself off
            return False
        self.use_cache = False
        slow = self.translate(sample, src, tgt)
        self.use_cache = fast == slow
        print(f"[translate] KV-cache {'on' if self.use_cache else 'off (output differed)'}")
        return self.use_cache

    def translate(self, texts: list[str], src: str, tgt: str) -> list[str]:
        with self._run:
            return self._translate(texts, src, tgt)

    def alternatives(self, text: str, src: str, tgt: str, n: int = 4) -> list[str]:
        """Several different translations of one sentence (the top beams), like Google's
        'other translations'."""
        direction = self._direction(src, tgt)
        tok, model = self._load(direction)
        batch = self.processor.preprocess_batch([text], src_lang=src, tgt_lang=tgt)
        with self._run, torch.inference_mode(), self._adapter(model, direction, tgt):
            inputs = tok(batch, truncation=True, padding="longest", return_tensors="pt",
                         return_attention_mask=True).to(self.device)
            beams = max(self.num_beams, n + 1)
            out = model.generate(**inputs, use_cache=self.use_cache, min_length=0, max_length=self.max_length,
                                 num_beams=beams, num_return_sequences=beams)
            decoded = tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        # one input, `beams` outputs: the processor must be told, or it waits for more inputs
        outs = self.processor.postprocess_batch(decoded, lang=tgt, num_return_sequences=beams)
        return list(dict.fromkeys(o.strip() for o in outs if o.strip()))[: n + 1]

    @torch.inference_mode()
    def _translate(self, texts: list[str], src: str, tgt: str) -> list[str]:
        direction = self._direction(src, tgt)
        tok, model = self._load(direction)
        with self._adapter(model, direction, tgt):
            return self._generate(tok, model, texts, src, tgt)

    def _generate(self, tok, model, texts: list[str], src: str, tgt: str) -> list[str]:
        batch = self.processor.preprocess_batch(texts, src_lang=src, tgt_lang=tgt)
        inputs = tok(batch, truncation=True, padding="longest",
                     return_tensors="pt", return_attention_mask=True).to(self.device)
        # Return several beams per sentence so politeness can be chosen (see formality.py)
        k = min(self.num_beams, 4) if (src == "eng_Latn" and tgt in formality.FORMS) else 1
        gen = dict(min_length=0, max_length=self.max_length, num_beams=self.num_beams, num_return_sequences=k)
        try:
            out = model.generate(**inputs, use_cache=self.use_cache, **gen)
        except Exception as e:
            if not self.use_cache:
                raise
            print(f"[translate] KV-cache failed ({type(e).__name__}); continuing without it")
            self.use_cache = False
            out = model.generate(**inputs, use_cache=False, **gen)
        decoded = tok.batch_decode(out, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=True)
        outs = self.processor.postprocess_batch(decoded, lang=tgt, num_return_sequences=k)
        if k == 1:
            return outs
        return [formality.pick(outs[i * k:(i + 1) * k], texts[i], src, tgt) for i in range(len(texts))]
