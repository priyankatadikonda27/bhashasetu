"""Photo translation, backend half.

1. Read text blocks with EasyOCR (CRAFT text detector + CRNN recogniser).
2. Erase the original text with OpenCV inpainting so translations can be drawn on top.
3. Estimate each block's text colour so the overlay matches the sign.

The browser draws the translated text (it shapes Indic scripts perfectly), so the server
never has to render Telugu/Hindi glyphs itself.
"""

import base64
import io
import os
import threading
import unicodedata

import numpy as np

from ..config import BEST

# FLORES code -> EasyOCR code. EasyOCR has no Malayalam, Gujarati, Punjabi or Odia models.
OCR_CODES = {
    "eng_Latn": "en", "hin_Deva": "hi", "mar_Deva": "mr", "ben_Beng": "bn", "asm_Beng": "as",
    "tel_Telu": "te", "kan_Knda": "kn", "tam_Taml": "ta", "urd_Arab": "ur",
}
# Reading at higher resolution was the single biggest accuracy gain in our benchmark
# (phone photo, small sign: Telugu CER 8.7% at 1600 px -> 1.9% at 3000 px).
MAX_SIDE = int(os.getenv("OCR_MAX_SIDE", "3400" if BEST else "3000"))
# Real Indic text often gets low confidence, so only very unsure, tiny fragments are dropped.
MIN_CONF = float(os.getenv("OCR_MIN_CONF", "0.05"))


def load_image(data: bytes) -> np.ndarray:
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:  # iPhone photos (HEIC)
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except ImportError:
        pass
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except UnidentifiedImageError as e:
        raise ValueError("That file isn't an image this app can open. Use a JPG, PNG or HEIC photo.") from e
    if min(img.size) < 32:
        raise ValueError("That image is too small to read.")
    scale = MAX_SIDE / max(img.size)
    if scale < 1:
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    return np.array(img)


def to_jpeg_b64(img: np.ndarray) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def text_colour(img: np.ndarray, x: int, y: int, w: int, h: int) -> str:
    """Background = median of the box border; text = pixels furthest from it."""
    crop = img[y:y + h, x:x + w].reshape(-1, 3).astype(np.int32)
    if len(crop) == 0:
        return "#000000"
    region = img[y:y + h, x:x + w]
    border = np.concatenate([region[0], region[-1], region[:, 0], region[:, -1]]).astype(np.int32)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(crop - bg, axis=1)
    fg = np.median(crop[dist >= np.percentile(dist, 90)], axis=0)
    if np.linalg.norm(fg - bg) < 60:  # low contrast -> pick black/white by background brightness
        fg = np.array([0, 0, 0]) if bg.mean() > 128 else np.array([255, 255, 255])
    r, g, b = (int(v) for v in fg)
    return f"#{r:02x}{g:02x}{b:02x}"


def erase_text(img: np.ndarray, polys: list) -> np.ndarray:
    import cv2
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    for p in polys:
        cv2.fillPoly(mask, [np.array(p, dtype=np.int32)], 255)
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=2)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    out = cv2.inpaint(bgr, mask, 7, cv2.INPAINT_TELEA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


import re  # noqa: E402

# Anusvara per script: OCR often reads it as the digit 0 or a Latin o in large text
_ANUSVARA = {(0x0C00, 0x0C7F): "\u0C02", (0x0900, 0x097F): "\u0902",
             (0x0C80, 0x0CFF): "\u0C82", (0x0980, 0x09FF): "\u0982"}


def fix_anusvara(text: str) -> str:
    def repl(m):
        cp = ord(m.group(1)[-1])
        for (lo, hi), mark in _ANUSVARA.items():
            if lo <= cp <= hi:
                return m.group(1) + mark
        return m.group(0)
    return re.sub(r"([\u0900-\u0CFF])\s?[0oO](?=\s|$|[,.)])", repl, text)


def has_letters(text: str) -> bool:
    return any(c.isalpha() or unicodedata.category(c) == "Mn" for c in text)


def _merge(a: dict, b: dict) -> dict:
    ax, ay, aw, ah = a["box"]; bx, by, bw, bh = b["box"]
    gap, h = bx - (ax + aw), min(ah, bh)
    # pieces of one word overlap a lot (e.g. a big title's anusvara read separately);
    # neighbouring words only touch or overlap by a few pixels
    touching = gap < -0.25 * h or (len(b["text"].strip()) == 1 and gap < 0.3 * h)
    nx, ny = min(ax, bx), min(ay, by)
    return {"text": a["text"] + ("" if touching else " ") + b["text"], "conf": min(a["conf"], b["conf"]),
            "polys": a["polys"] + b["polys"], "box": [nx, ny, max(ax + aw, bx + bw) - nx, max(ay + ah, by + bh) - ny],
            "line_h": max(a.get("line_h", ah), bh)}


def group_lines(words: list[dict]) -> list[dict]:
    """1) words -> lines: same row and near each other, read left to right;
    2) lines -> blocks: stacked lines of one sign/paragraph, so they translate as one sentence.
    List/table rows (a line with a number on the same row, like a menu item and its price)
    are never merged, and number-only text is left untouched on the photo."""
    lines: list[dict] = []
    for w in sorted(words, key=lambda w: w["box"][0]):
        x, y, _, h = w["box"]
        cy = y + h / 2
        for ln in lines:
            lx, ly, lw, lh = ln["box"]
            same_row = abs(cy - (ly + lh / 2)) < 0.5 * max(h, ln["line_h"])
            near = x - (lx + lw) < 2.0 * max(h, ln["line_h"])
            # numbers (prices, calories) never join words: keeps list rows and columns apart
            same_kind = has_letters(w["text"]) == has_letters(ln["text"]) or len(w["text"].strip()) == 1
            if same_row and near and same_kind:
                ln.update(_merge(ln, w))
                break
        else:
            lines.append({**w, "line_h": h})
    for ln in lines:
        ln["text"] = fix_anusvara(ln["text"])
        ln["numeric"] = not has_letters(ln["text"])
    for ln in lines:  # a text line with a number on the same row is a list/table row
        cy = ln["box"][1] + ln["box"][3] / 2
        ln["row"] = (not ln["numeric"]) and any(
            o["numeric"] and abs(cy - (o["box"][1] + o["box"][3] / 2)) < 0.5 * max(ln["line_h"], o["line_h"])
            for o in lines if o is not ln)

    blocks: list[dict] = []
    for ln in sorted((l for l in lines if not l["numeric"]), key=lambda l: (l["box"][1], l["box"][0])):
        x, y, w, h = ln["box"]
        for b in ([] if ln["row"] else blocks):
            if b["row"]:
                continue
            bx, by, bw, bh = b["box"]
            gap = y - (by + bh)
            overlap = min(bx + bw, x + w) - max(bx, x)
            lh, bh_line = ln["line_h"], b["line_h"]
            if -0.3 * lh <= gap <= 0.8 * min(lh, bh_line) and overlap > 0.3 * min(w, bw) \
                    and max(lh, bh_line) / min(lh, bh_line) < 1.6:
                nx, ny = min(bx, x), min(by, y)
                b.update(text=b["text"] + " " + ln["text"], polys=b["polys"] + ln["polys"],
                         conf=min(b["conf"], ln["conf"]), line_h=max(bh_line, lh),
                         box=[nx, ny, max(bx + bw, x + w) - nx, max(by + bh, y + h) - ny])
                break
        else:
            blocks.append(dict(ln))
    for b in blocks:
        for k in ("line_h", "numeric", "row"):
            b.pop(k, None)
        b["conf"] = round(b["conf"], 2)
    return blocks


class PhotoOCR:
    name = "easyocr"

    def __init__(self):
        self._readers: dict[str, object] = {}
        self._lock = threading.Lock()
        self._run = threading.Lock()  # EasyOCR is not thread-safe

    def supports(self, lang: str) -> bool:
        return lang in OCR_CODES

    def _reader(self, lang: str, gpu: bool = True):
        key = (lang, gpu)
        with self._lock:
            if key not in self._readers:
                import easyocr
                import torch
                code = OCR_CODES[lang]
                langs = [code] if code == "en" else [code, "en"]
                use_gpu = gpu and (torch.cuda.is_available() or torch.backends.mps.is_available()) \
                    and os.getenv("OCR_DEVICE", "gpu") == "gpu"
                self._readers[key] = easyocr.Reader(langs, gpu=use_gpu, verbose=False)
        return self._readers[key]

    def _readtext(self, img: np.ndarray, lang: str) -> list:
        kw = dict(paragraph=False, decoder="greedy")
        try:
            return self._reader(lang).readtext(img, **kw)
        except RuntimeError as e:  # an op missing on the Mac GPU -> CPU
            print(f"[ocr] GPU failed ({e}); using CPU")
            return self._reader(lang, gpu=False).readtext(img, **kw)

    def read(self, data: bytes, lang: str) -> dict:
        img = load_image(data)
        with self._run:
            results = self._readtext(img, lang)
        lines = []
        for poly, text, conf in results:
            text = text.strip()
            if not text or conf < MIN_CONF or (len(text) <= 2 and conf < 0.3):
                continue  # clutter mistaken for text
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            x, y = max(int(min(xs)), 0), max(int(min(ys)), 0)
            w, h = int(max(xs)) - x, int(max(ys)) - y
            if w < 4 or h < 4:
                continue
            lines.append({"text": text, "box": [x, y, w, h], "conf": float(conf), "polys": [poly]})
        blocks = group_lines(lines)
        polys = [p for b in blocks for p in b.pop("polys")]
        for b in blocks:
            b["color"] = text_colour(img, *b["box"])
        clean = erase_text(img, polys) if polys else img
        return {
            "width": int(img.shape[1]), "height": int(img.shape[0]),
            "original": to_jpeg_b64(img), "clean": to_jpeg_b64(clean), "blocks": blocks,
        }
