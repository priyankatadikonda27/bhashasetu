"""Logic tests for the real model wrappers, with the network/model parts stubbed out."""
import os

os.environ["PRELOAD"] = "0"

import pytest  # noqa: E402

it2 = pytest.importorskip("app.translators.indictrans2")


class Stub(it2.IndicTrans2):
    """IndicTrans2 without loading weights: _translate is replaced."""
    def __init__(self, fast_out, slow_out, fast_raises=False):
        self.use_cache, self.num_beams = True, 3
        self._run = __import__("threading").Lock()
        self.fast_out, self.slow_out, self.fast_raises = fast_out, slow_out, fast_raises

    def _translate(self, texts, src, tgt):
        if self.use_cache:
            if self.fast_raises:
                self.use_cache = False  # what the real fallback does
                return self.slow_out
            return self.fast_out
        return self.slow_out


def test_cache_kept_when_outputs_match():
    s = Stub(["x"], ["x"])
    assert s.self_check() is True and s.use_cache


def test_cache_disabled_when_outputs_differ():
    s = Stub(["garbage"], ["x"])
    assert s.self_check() is False and not s.use_cache


def test_cache_stays_off_if_fast_path_raised():
    s = Stub(["x"], ["x"], fast_raises=True)
    assert s.self_check() is False and not s.use_cache


def test_best_model_falls_back_to_fast(monkeypatch):
    loaded = []

    class Tok:
        @staticmethod
        def from_pretrained(name, **kw):
            if "1B" in name:
                raise OSError("gated")
            loaded.append(name)
            return object()

    class M:
        @staticmethod
        def from_pretrained(name, **kw):
            class Model:
                def to(self, d): return self
                def eval(self): return self
            return Model()

    monkeypatch.setattr(it2, "AutoTokenizer", Tok)
    monkeypatch.setattr(it2, "AutoModelForSeq2SeqLM", M)
    monkeypatch.setattr(it2, "MODELS", it2.MODELS_BEST)
    t = it2.IndicTrans2.__new__(it2.IndicTrans2)
    t._cache, t._lock, t.device = {}, __import__("threading").Lock(), "cpu"
    t._load("en-indic")
    assert loaded == [it2.MODELS_FAST["en-indic"]]


# ---------- politeness + multi-candidate post-processing (real IndicProcessor) ----------
import threading as _th  # noqa: E402


def _run_with_timeout(fn, secs=20):
    box = {}
    t = _th.Thread(target=lambda: box.update(out=fn()), daemon=True)
    t.start(); t.join(secs)
    assert not t.is_alive(), "translation hung"
    return box["out"]


def _stub_translator(candidates_per_input):
    import torch
    from IndicTransToolkit.processor import IndicProcessor

    class Enc(dict):
        def to(self, d): return self

    class Tok:
        def __call__(self, batch, **kw):
            n = len(batch)
            return Enc(input_ids=torch.zeros((n, 3), dtype=torch.long), attention_mask=torch.ones((n, 3)))
        def batch_decode(self, out, **kw):
            return [c for cands in candidates_per_input for c in cands[: out.shape[0] // len(candidates_per_input)]]

    class Model:
        def generate(self, input_ids=None, num_return_sequences=1, **kw):
            return torch.zeros((input_ids.shape[0] * num_return_sequences, 4), dtype=torch.long)

    t = it2.IndicTrans2.__new__(it2.IndicTrans2)
    t.processor, t.device, t.use_cache, t.num_beams, t.max_length = IndicProcessor(inference=True), "cpu", True, 3, 64
    t._run, t._lock, t._cache = _th.Lock(), _th.Lock(), {}
    t._load = lambda direction: (Tok(), Model())
    return t


def test_polite_you_is_preferred_and_nothing_hangs():
    t = _stub_translator([["तेरा नाम क्या है?", "आपका नाम क्या है?", "तुम्हारा नाम क्या है?"],
                          ["रेलवे स्टेशन कहाँ है?", "रेलवे स्टेशन किधर है?", "स्टेशन कहाँ है?"]])
    out = _run_with_timeout(lambda: t.translate(["What is your name?", "Where is the railway station?"], "eng_Latn", "hin_Deva"))
    assert out == ["आपका नाम क्या है?", "रेलवे स्टेशन कहाँ है?"]


def test_alternatives_do_not_hang():
    t = _stub_translator([["मीरा", "आपका नाम क्या है?", "तेरा नाम क्या है?", "आप का नाम?"]])
    t.num_beams = 4
    out = _run_with_timeout(lambda: t.alternatives("What is your name?", "eng_Latn", "hin_Deva", n=3))
    assert len(out) >= 2


def test_formality_rules():
    from app.translators import formality as F
    assert F.pick(["నీ పేరేమిటి?", "మీ పేరు ఏమిటి?"], "What is your name?", "eng_Latn", "tel_Telu") == "మీ పేరు ఏమిటి?"
    assert F.pick(["నీళ్లు ఇవ్వండి", "నీరు ఇవ్వండి"], "Give water", "eng_Latn", "tel_Telu") == "నీళ్లు ఇవ్వండి"  # no 'you': untouched
    assert F.pick(["నీ పేరేమిటి?", "మీ పేరు ఏమిటి?"], "What is your name?", "eng_Latn", "tel_Telu", mode="casual") == "నీ పేరేమిటి?"
    assert F.pick(["तेरा नाम?"], "your name", "eng_Latn", "hin_Deva") == "तेरा नाम?"  # nothing better: keep best


def test_finetuned_adapter_used_only_for_its_language():
    from app.translators.indictrans2 import IndicTrans2

    class M:  # stands in for a PeftModel
        disabled = 0
        def disable_adapter(self):
            import contextlib
            M.disabled += 1
            return contextlib.nullcontext()

    t = IndicTrans2.__new__(IndicTrans2)
    t._adapted = {"en-indic": {"tel_Telu"}}
    with t._adapter(M(), "en-indic", "tel_Telu"):
        pass
    assert M.disabled == 0          # Telugu: our fine-tuned adapter stays on
    with t._adapter(M(), "en-indic", "hin_Deva"):
        pass
    assert M.disabled == 1          # Hindi: original model
    with t._adapter(object(), "en-indic", "hin_Deva"):
        pass                        # plain model without adapters: no-op
