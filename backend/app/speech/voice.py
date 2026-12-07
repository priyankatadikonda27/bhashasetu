"""Speak translations in the user's own voice.

Pipeline: standard voice (Indic Parler-TTS or MMS-TTS) -> OpenVoice V2 tone-colour converter.
The converter swaps the *timbre* (who it sounds like) and keeps the words, rhythm and
pronunciation, so it works for every language.

The user's voice is stored only as a 256-number embedding on this machine (data/voices/).
"""

import io
import os
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np

from .tts import to_wav

REPO = "myshell-ai/OpenVoiceV2"
VOICES = Path(__file__).resolve().parents[2] / "data" / "voices"
MIN_SECONDS = 5
# 1.0 = plain conversion; >1 pushes further away from the standard voice toward yours
STRENGTH = float(os.getenv("VOICE_STRENGTH", "1.6"))


def _decode(audio: bytes, sr: int) -> np.ndarray:
    from faster_whisper import decode_audio
    with tempfile.NamedTemporaryFile(suffix=".audio") as f:
        f.write(audio)
        f.flush()
        return decode_audio(f.name, sampling_rate=sr)


def _read_wav(data: bytes, sr: int) -> np.ndarray:
    """Read a 16-bit mono WAV (as made by MMS-TTS) and resample linearly to `sr`."""
    with wave.open(io.BytesIO(data)) as w:
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    if rate == sr:
        return pcm
    n = int(len(pcm) * sr / rate)
    return np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.float32)


def _trim_silence(wav: np.ndarray, sr: int, thresh: float = 0.02) -> np.ndarray:
    """Drop quiet frames so the voice embedding is built from speech only."""
    frame = int(sr * 0.03)
    n = len(wav) // frame
    if n == 0:
        return wav
    frames = wav[: n * frame].reshape(n, frame)
    keep = np.sqrt((frames ** 2).mean(axis=1)) > thresh * max(np.abs(wav).max(), 1e-6)
    return frames[keep].reshape(-1) if keep.any() else wav


class VoiceCloner:
    name = "openvoice-v2"

    def __init__(self, model=None, hps=None):
        if model is None:
            model, hps = self._load()
        self.model, self.hps = model, hps
        self.sr = hps.data.sampling_rate
        self._lock = threading.Lock()
        VOICES.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _load():
        import torch
        from huggingface_hub import hf_hub_download
        from .openvoice_vc import hparams
        from .openvoice_vc.models import SynthesizerTrn

        cfg = hf_hub_download(REPO, "converter/config.json")
        ckpt = hf_hub_download(REPO, "converter/checkpoint.pth")
        hps = hparams.load(cfg)
        model = SynthesizerTrn(
            len(getattr(hps, "symbols", [])),
            hps.data.filter_length // 2 + 1,
            n_speakers=hps.data.n_speakers,
            **vars(hps.model),
        ).eval()
        try:
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
        except Exception:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=False)
        return model, hps

    # ---------- embeddings ----------
    def _spec(self, wav: np.ndarray):
        import torch
        from .openvoice_vc.mel_processing import spectrogram_torch
        d = self.hps.data
        y = torch.FloatTensor(wav).unsqueeze(0)
        return spectrogram_torch(y, d.filter_length, d.sampling_rate, d.hop_length, d.win_length)

    def _embed(self, wav: np.ndarray):
        import torch
        with torch.inference_mode():
            return self.model.ref_enc(self._spec(wav).transpose(1, 2)).unsqueeze(-1)

    # ---------- enrolment ----------
    @staticmethod
    def _path(name: str) -> Path:
        return VOICES / f"{name}.pt"

    def enroll(self, audio: bytes, name: str = "me") -> float:
        import torch
        wav = _trim_silence(_decode(audio, self.sr), self.sr)
        seconds = len(wav) / self.sr
        if seconds < MIN_SECONDS:
            raise ValueError(f"Only {seconds:.1f}s of speech heard — please record at least {MIN_SECONDS}s.")
        torch.save(self._embed(wav), self._path(name))
        return round(seconds, 1)

    # ---------- conversion ----------
    def convert(self, wav_bytes: bytes, name: str = "me", tau: float = 0.3,
                strength: float | None = None) -> bytes:
        import torch
        import torch.nn.functional as F
        strength = STRENGTH if strength is None else strength
        mine = torch.load(self._path(name), map_location="cpu", weights_only=True)
        src_wav = _read_wav(wav_bytes, self.sr)
        with self._lock, torch.inference_mode():
            spec = self._spec(src_wav)
            src = self.model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)
            # Extrapolate past "me" along the src->me direction to make the change audible
            tgt = src + strength * (mine - src)
            lengths = torch.LongTensor([spec.size(-1)])
            out = self.model.voice_conversion(spec, lengths, sid_src=src, sid_tgt=tgt, tau=tau)[0][0, 0]
            out_np = out.cpu().numpy()
            after = self.model.ref_enc(self._spec(out_np).transpose(1, 2)).unsqueeze(-1)
            sim = lambda a, b: F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
            print(f"[voice] similarity to you: standard={sim(src, mine):.2f} -> converted={sim(after, mine):.2f} "
                  f"(strength {strength})")
        return to_wav(out_np / max(abs(out_np).max(), 1e-6) * 0.95, self.sr)
