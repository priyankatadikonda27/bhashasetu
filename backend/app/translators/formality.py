"""Politeness for 'you'.

English 'you' has no polite/informal distinction, but Indian languages do (మీరు/నువ్వు,
आप/तुम/तू, ...). Translation models sometimes pick the informal form, which can sound rude to
a stranger (we measured this against Google: 'What is your name?' -> 'తేరా/నీ' instead of
'आपका/మీ'). The model's beam search already produces several candidates; when the best one
uses an informal 'you' and another top candidate uses the polite form, we prefer the polite one.

FORMALITY=polite (default) | casual (prefer informal) | off
"""

import os
import re

FORMALITY = os.getenv("FORMALITY", "polite").lower()

# (informal words, polite words) per target language: whole words only
FORMS = {
    "hin_Deva": ("तू तुझे तुझको तेरा तेरी तेरे तुम तुम्हें तुम्हारा तुम्हारी तुम्हारे",
                 "आप आपको आपका आपकी आपके आपसे आपने"),
    "mar_Deva": ("तू तुला तुझा तुझी तुझे तुझ्या",
                 "आपण आपल्याला आपला आपली तुम्ही तुम्हाला तुमचा तुमची तुमचे तुमच्या"),
    "tel_Telu": ("నువ్వు నువు నీవు నీ నీకు నిన్ను నీది నీతో",
                 "మీరు మీ మీకు మిమ్మల్ని మీది మీతో"),
    "tam_Taml": ("நீ உன் உனக்கு உன்னை உன்னுடைய",
                 "நீங்கள் உங்கள் உங்களுக்கு உங்களை உங்களுடைய"),
    "kan_Knda": ("ನೀನು ನಿನ್ನ ನಿನಗೆ ನಿನ್ನನ್ನು",
                 "ನೀವು ನಿಮ್ಮ ನಿಮಗೆ ನಿಮ್ಮನ್ನು"),
    "mal_Mlym": ("നീ നിന്റെ നിനക്ക് നിന്നെ",
                 "നിങ്ങൾ നിങ്ങളുടെ നിങ്ങൾക്ക് നിങ്ങളെ താങ്കൾ താങ്കളുടെ"),
    "ben_Beng": ("তুই তোর তোকে তুমি তোমার তোমাকে",
                 "আপনি আপনার আপনাকে"),
    "guj_Gujr": ("તું તારું તારી તારો તને",
                 "તમે તમારું તમારી તમારો તમને આપ આપનું"),
}
FORMS = {k: (set(a.split()), set(b.split())) for k, (a, b) in FORMS.items()}
_YOU = re.compile(r"\byou(r|rs|rself|rselves)?\b", re.IGNORECASE)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\s.,!?;:\"'()।॥]+", text))


def register(text: str, tgt: str) -> str | None:
    """'polite', 'casual' or None if the sentence has no 'you' word in tgt."""
    if tgt not in FORMS:
        return None
    informal, polite = FORMS[tgt]
    w = _words(text)
    if w & polite:
        return "polite"
    if w & informal:
        return "casual"
    return None


def pick(candidates: list[str], source: str, src: str, tgt: str, mode: str | None = None) -> str:
    """Choose among the model's top candidates (best first) according to FORMALITY."""
    mode = mode or FORMALITY
    if not candidates or mode == "off" or src != "eng_Latn" or tgt not in FORMS or not _YOU.search(source):
        return candidates[0] if candidates else ""
    want = "polite" if mode == "polite" else "casual"
    if register(candidates[0], tgt) in (want, None):
        return candidates[0]
    for c in candidates[1:]:
        if register(c, tgt) == want:
            return c
    return candidates[0]  # no candidate in the wanted register: keep the model's best

