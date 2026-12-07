"""Lightweight script-based language detection.
Scripts shared by several languages (Devanagari: Hindi/Marathi, Bengali: Bengali/Assamese)
fall back to the most common one; the user can override."""

SCRIPT_RANGES = [
    ((0x0900, 0x097F), "hin_Deva"),
    ((0x0980, 0x09FF), "ben_Beng"),
    ((0x0A00, 0x0A7F), "pan_Guru"),
    ((0x0A80, 0x0AFF), "guj_Gujr"),
    ((0x0B00, 0x0B7F), "ory_Orya"),
    ((0x0B80, 0x0BFF), "tam_Taml"),
    ((0x0C00, 0x0C7F), "tel_Telu"),
    ((0x0C80, 0x0CFF), "kan_Knda"),
    ((0x0D00, 0x0D7F), "mal_Mlym"),
    ((0x0600, 0x06FF), "urd_Arab"),
]

# Marathi/Assamese-specific characters to split shared scripts
MARATHI_HINTS = set("ळ")
ASSAMESE_HINTS = set("ৰৱ")

# Very common words, to split languages that share a script
WORDS = {
    "eng_Latn": "the and is are was to of in it you i my your this that what where how with for not have do".split(),
    "hin_Deva": "है हैं और नहीं मैं क्या का की के को में से हम आप यह वह था".split(),
    "mar_Deva": "आहे आहेत आणि नाही मी तू काय होते आम्ही तुम्ही हे ते मला तुला".split(),
}


def contains_script(text: str, code: str) -> bool:
    """True if any character of `code`'s script appears in text (for non-Latin scripts)."""
    for (lo, hi), c in SCRIPT_RANGES:
        if c == code or (code == "mar_Deva" and c == "hin_Deva") or (code == "asm_Beng" and c == "ben_Beng"):
            if any(lo <= ord(ch) <= hi for ch in text):
                return True
    return False


def _word_vote(text: str, candidates: list[str]) -> str | None:
    import re
    words = re.findall(r"[^\W\d_][^\s.,!?;:¿¡\"'()।]*", text.lower())
    scores = {c: sum(w in WORDS[c] for w in words) for c in candidates}
    best = max(scores, key=scores.get)
    ranked = sorted(scores.values(), reverse=True)
    return best if ranked[0] >= 1 and ranked[0] > (ranked[1] if len(ranked) > 1 else 0) else None


def detect(text: str) -> dict:
    counts: dict[str, int] = {}
    latin = 0
    for ch in text:
        cp = ord(ch)
        if ch.isascii() and ch.isalpha():
            latin += 1
            continue
        for (lo, hi), code in SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[code] = counts.get(code, 0) + 1
                break

    total = latin + sum(counts.values())
    if total == 0:
        return {"code": "eng_Latn", "confidence": 0.0, "code_mixed": False}

    best, best_n = max(counts.items(), key=lambda kv: kv[1], default=("eng_Latn", 0))
    if latin > best_n:
        best, best_n = "eng_Latn", latin

    if best == "hin_Deva":
        best = "mar_Deva" if MARATHI_HINTS & set(text) else (_word_vote(text, ["hin_Deva", "mar_Deva"]) or "hin_Deva")
    if best == "ben_Beng" and ASSAMESE_HINTS & set(text):
        best = "asm_Beng"

    mixed = latin > 0 and sum(counts.values()) > 0 and min(latin, sum(counts.values())) / total > 0.15
    return {"code": best, "confidence": round(best_n / total, 2), "code_mixed": mixed}
