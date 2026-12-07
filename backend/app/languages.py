"""Language registry: English + 12 Indian languages. Codes follow FLORES-200 (used by IndicTrans2)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str        # FLORES-200 code, e.g. "tel_Telu"
    name: str
    native: str
    script: str
    group: str       # "indic" | "english"


LANGUAGES: dict[str, Language] = {l.code: l for l in [
    Language("eng_Latn", "English",   "English",  "Latin",      "english"),
    Language("hin_Deva", "Hindi",     "हिन्दी",      "Devanagari", "indic"),
    Language("ben_Beng", "Bengali",   "বাংলা",      "Bengali",    "indic"),
    Language("tel_Telu", "Telugu",    "తెలుగు",     "Telugu",     "indic"),
    Language("mar_Deva", "Marathi",   "मराठी",      "Devanagari", "indic"),
    Language("tam_Taml", "Tamil",     "தமிழ்",      "Tamil",      "indic"),
    Language("urd_Arab", "Urdu",      "اردو",       "Arabic",     "indic"),
    Language("guj_Gujr", "Gujarati",  "ગુજરાતી",     "Gujarati",   "indic"),
    Language("kan_Knda", "Kannada",   "ಕನ್ನಡ",      "Kannada",    "indic"),
    Language("mal_Mlym", "Malayalam", "മലയാളം",    "Malayalam",  "indic"),
    Language("ory_Orya", "Odia",      "ଓଡ଼ିଆ",       "Odia",       "indic"),
    Language("pan_Guru", "Punjabi",   "ਪੰਜਾਬੀ",      "Gurmukhi",   "indic"),
    Language("asm_Beng", "Assamese",  "অসমীয়া",     "Bengali",    "indic"),
]}


def get(code: str) -> Language:
    if code not in LANGUAGES:
        raise KeyError(f"Unsupported language: {code}")
    return LANGUAGES[code]
