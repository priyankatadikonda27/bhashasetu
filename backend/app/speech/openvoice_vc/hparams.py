import json


class HParams:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, HParams(**v) if isinstance(v, dict) else v)

    def keys(self):
        return self.__dict__.keys()

    def __getitem__(self, k):
        return getattr(self, k)

    def __iter__(self):
        return iter(self.__dict__)


def load(path: str) -> HParams:
    with open(path, encoding="utf-8") as f:
        return HParams(**json.load(f))
