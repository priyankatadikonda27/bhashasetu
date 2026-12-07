"""One switch for speed vs accuracy.

QUALITY=fast (default): distilled / small models, greedy speech decoding. Quick on a laptop.
QUALITY=best: 1B IndicTrans2, Whisper-medium fine-tunes, wider beam search.
              Roughly 2-4x slower and ~8 GB more downloads. Falls back to the fast
              model automatically if a large one can't be loaded.
"""

import os

QUALITY = os.getenv("QUALITY", "fast").lower()
BEST = QUALITY == "best"

TRANSLATE_BEAMS = int(os.getenv("TRANSLATE_BEAMS", "5" if BEST else "3"))
ASR_BEAMS = int(os.getenv("ASR_BEAMS", "4" if BEST else "1"))

# PUBLIC_DEMO=1 for a hosted website: "My voice" is switched off, because a recording saved
# on a shared server would be used for every visitor.
PUBLIC_DEMO = os.getenv("PUBLIC_DEMO", "0") == "1"
