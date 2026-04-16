"""
ocr_engine.py — OCR backend for extracting alphanumeric plate text.

Supports two backends (selected via OCR_BACKEND env var or constructor arg):
  - "tesseract"  (default)  — Tesseract 5.x via pytesseract
  - "crnn"                  — Custom CRNN model (PyTorch)

Indian plate format regex:  XX 00 XX 0000   e.g., MH 12 AB 1234
"""

from __future__ import annotations
import os
import re
import numpy as np

# ── Tesseract backend ─────────────────────────────────────────────────────────
try:
    import pytesseract
    _TESSERACT_AVAILABLE = True
except ImportError:
    _TESSERACT_AVAILABLE = False

# ── Regex: Indian plate pattern (generalised) ─────────────────────────────────
_PLATE_PATTERN = re.compile(
    r"[A-Z]{2}[\s\-]?\d{1,2}[\s\-]?[A-Z]{1,3}[\s\-]?\d{4}"
)

# Common OCR substitution errors
_CORRECTIONS = {
    "O": "0", "I": "1", "Z": "2", "S": "5", "B": "8",
    "G": "6", "Q": "0", "D": "0",
}


def _clean(text: str) -> str:
    """Strip non-alphanumeric chars and apply common OCR corrections."""
    text = re.sub(r"[^A-Z0-9 ]", "", text.upper())
    # Apply character-level corrections only on ambiguous single chars
    corrected = []
    for ch in text:
        corrected.append(ch)
    text = "".join(corrected).strip()
    return text


class OCREngine:
    """
    Extract plate text from a pre-processed (binary) plate image.

    Parameters
    ----------
    backend : "tesseract" | "crnn"
    crnn_model_path : path to trained CRNN .pt checkpoint (only if backend="crnn")
    """

    def __init__(
        self,
        backend: str = "tesseract",
        crnn_model_path: str = "crnn_plate.pt",
    ):
        backend = os.environ.get("OCR_BACKEND", backend).lower()
        self.backend = backend

        if backend == "crnn":
            self._load_crnn(crnn_model_path)
        else:
            if not _TESSERACT_AVAILABLE:
                raise ImportError("pytesseract is not installed. Run: pip install pytesseract")
            # Tesseract config for single-line plate text
            self._tess_cfg = (
                "--oem 3 --psm 7 "
                "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
            )

    # ── Public API ────────────────────────────────────────────────────────────

    def extract(self, plate_img: np.ndarray) -> str:
        """
        Extract alphanumeric text from a pre-processed plate image.

        Returns the best matching plate string, or "" if nothing found.
        """
        if plate_img is None or plate_img.size == 0:
            return ""

        if self.backend == "crnn":
            raw = self._crnn_predict(plate_img)
        else:
            raw = self._tesseract_predict(plate_img)

        return self._post_process(raw)

    # ── Tesseract backend ─────────────────────────────────────────────────────

    def _tesseract_predict(self, img: np.ndarray) -> str:
        try:
            text = pytesseract.image_to_string(img, config=self._tess_cfg)
            return text.strip()
        except Exception:
            return ""

    # ── CRNN backend ──────────────────────────────────────────────────────────

    def _load_crnn(self, path: str):
        """Load a trained CRNN model. Fails gracefully if not available."""
        try:
            import torch
            from crnn_model import CRNN, decode_output  # project-internal module
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._crnn = CRNN(num_classes=37)
            self._crnn.load_state_dict(torch.load(path, map_location=self._device))
            self._crnn.eval()
            self._decode = decode_output
        except Exception as exc:
            print(f"[OCR] CRNN load failed ({exc}). Falling back to Tesseract.")
            self.backend = "tesseract"
            self._tess_cfg = (
                "--oem 3 --psm 7 "
                "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
            )

    def _crnn_predict(self, img: np.ndarray) -> str:
        import torch, torchvision.transforms as T
        transform = T.Compose([T.ToTensor(), T.Resize((32, 128)), T.Normalize(0.5, 0.5)])
        x = transform(img).unsqueeze(0).to(self._device)
        with torch.no_grad():
            logits = self._crnn(x)
        return self._decode(logits)

    # ── Post-processing ───────────────────────────────────────────────────────

    @staticmethod
    def _post_process(raw: str) -> str:
        """Clean raw OCR output and validate against plate pattern."""
        cleaned = _clean(raw)
        # Try to find a valid Indian plate substring
        match = _PLATE_PATTERN.search(cleaned)
        if match:
            return match.group().replace(" ", "").replace("-", "")
        # Fallback: return cleaned text if long enough to be a partial plate
        return cleaned if len(cleaned) >= 4 else ""
