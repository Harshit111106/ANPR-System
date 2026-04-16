"""
preprocessor.py — Image pre-processing pipeline for number plate crops.

Pipeline order:
  1. Resize to a fixed height (preserving aspect ratio)
  2. Convert to grayscale
  3. CLAHE contrast enhancement
  4. Gaussian denoising
  5. Deskew (correct slight rotation)
  6. Adaptive binarisation (Otsu)
  7. Morphological cleanup
"""

from __future__ import annotations
import cv2
import numpy as np


class PlatePreprocessor:
    """Transform a raw plate crop into a clean, binarised image for OCR."""

    TARGET_HEIGHT = 64      # All plates resized to this height
    CLAHE_CLIP    = 3.0
    CLAHE_TILE    = (8, 8)

    def __init__(self):
        self._clahe = cv2.createCLAHE(
            clipLimit=self.CLAHE_CLIP,
            tileGridSize=self.CLAHE_TILE,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def process(self, crop: np.ndarray) -> np.ndarray:
        """
        Full pre-processing pipeline.

        Parameters
        ----------
        crop : BGR image of the detected plate region.

        Returns
        -------
        Binary (0/255) grayscale image ready for OCR.
        """
        if crop is None or crop.size == 0:
            return np.zeros((self.TARGET_HEIGHT, self.TARGET_HEIGHT), dtype=np.uint8)

        img = self._resize(crop)
        img = self._to_gray(img)
        img = self._enhance_contrast(img)
        img = self._denoise(img)
        img = self._deskew(img)
        img = self._binarise(img)
        img = self._morphology(img)
        return img

    # ── Pipeline steps ────────────────────────────────────────────────────────

    def _resize(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if h == 0:
            return img
        scale = self.TARGET_HEIGHT / h
        new_w = max(1, int(w * scale))
        return cv2.resize(img, (new_w, self.TARGET_HEIGHT), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def _to_gray(img: np.ndarray) -> np.ndarray:
        if len(img.shape) == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

    def _enhance_contrast(self, img: np.ndarray) -> np.ndarray:
        return self._clahe.apply(img)

    @staticmethod
    def _denoise(img: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(img, (3, 3), 0)

    @staticmethod
    def _deskew(img: np.ndarray) -> np.ndarray:
        """
        Estimate and correct small rotation using moments.
        Works best for ±10° tilt; skips correction if image is too small.
        """
        if img.shape[1] < 20:
            return img
        coords = np.column_stack(np.where(img > 0))
        if len(coords) < 5:
            return img
        angle = cv2.minAreaRect(coords)[-1]
        # minAreaRect returns angles in [-90, 0); normalise
        if angle < -45:
            angle += 90
        if abs(angle) > 15:        # ignore large angles (likely detection error)
            return img
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _binarise(img: np.ndarray) -> np.ndarray:
        # Otsu thresholding after Gaussian blur (already applied)
        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    @staticmethod
    def _morphology(img: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        # Opening removes small noise, closing fills small gaps in characters
        img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel, iterations=1)
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=1)
        return img
