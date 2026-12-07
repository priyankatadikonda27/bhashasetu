from abc import ABC, abstractmethod


class Translator(ABC):
    name: str = "base"

    @abstractmethod
    def supports(self, src: str, tgt: str) -> bool: ...

    @abstractmethod
    def translate(self, texts: list[str], src: str, tgt: str) -> list[str]: ...
