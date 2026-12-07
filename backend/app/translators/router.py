"""Picks the right backend per language pair (currently IndicTrans2 for everything)."""

from .base import Translator


class Router:
    def __init__(self, backends: list[Translator]):
        self.backends = backends

    def pick(self, src: str, tgt: str) -> Translator:
        for b in self.backends:
            if b.supports(src, tgt):
                return b
        raise ValueError(f"No translator for {src} -> {tgt}")
