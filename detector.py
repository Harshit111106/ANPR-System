"""
detector.py — YOLOv8-based vehicle and number plate detector.

Two-stage detection:
  Stage 1 : Detect vehicles (car, truck, motorbike) in the full frame.
  Stage 2 : Detect number plates inside each vehicle crop.

The plate model is a YOLOv8 model fine-tuned on ANPR datasets.
If only a single model is available, set VEHICLE_MODEL_PATH = PLATE_MODEL_PATH
and detect plates directly in the full frame.
"""

from __future__ import annotations
import cv2
import numpy as np
from ultralytics import YOLO

# ── Model paths ───────────────────────────────────────────────────────────────
# Replace these paths with your trained weights.
# Download pre-trained weights:
#   Vehicle: yolov8n.pt  (COCO-pretrained — classes include car/truck/motorcycle)
#   Plate  : train your own or use a community checkpoint
VEHICLE_MODEL_PATH = "yolov8n.pt"        # COCO classes
PLATE_MODEL_PATH   = "yolov8n_plate.pt"  # Fine-tuned on plate annotations

# COCO class IDs for vehicles
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class PlateDetector:
    """Detect number plates in a BGR frame and return bounding boxes."""

    def __init__(self, conf_threshold: float = 0.45):
        self.conf = conf_threshold
        self._vehicle_model = YOLO(VEHICLE_MODEL_PATH)
        self._plate_model   = YOLO(PLATE_MODEL_PATH)

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Returns a list of dicts:
            {"bbox": (x1, y1, x2, y2), "conf": float}
        Coordinates are absolute pixels in the original frame.
        """
        results = []
        h, w = frame.shape[:2]

        # Stage 1 — find vehicles
        vehicle_boxes = self._detect_vehicles(frame, w, h)

        if vehicle_boxes:
            # Stage 2 — detect plates inside each vehicle ROI
            for vx1, vy1, vx2, vy2 in vehicle_boxes:
                roi = frame[vy1:vy2, vx1:vx2]
                if roi.size == 0:
                    continue
                plates = self._detect_plates(roi)
                for px1, py1, px2, py2, conf in plates:
                    # Translate back to full-frame coordinates
                    results.append({
                        "bbox": (vx1 + px1, vy1 + py1, vx1 + px2, vy1 + py2),
                        "conf": float(conf),
                    })
        else:
            # Fallback: detect plates in full frame (useful for static cameras)
            for px1, py1, px2, py2, conf in self._detect_plates(frame):
                results.append({"bbox": (px1, py1, px2, py2), "conf": float(conf)})

        return results

    # ── Private helpers ───────────────────────────────────────────────────────

    def _detect_vehicles(self, frame, w, h) -> list[tuple]:
        """Return list of (x1,y1,x2,y2) for detected vehicles."""
        out = self._vehicle_model(frame, conf=self.conf, verbose=False)[0]
        boxes = []
        for box in out.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # Clamp to frame boundaries
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            boxes.append((x1, y1, x2, y2))
        return boxes

    def _detect_plates(self, roi: np.ndarray) -> list[tuple]:
        """Return list of (x1,y1,x2,y2,conf) inside the given ROI."""
        h, w = roi.shape[:2]
        out = self._plate_model(roi, conf=self.conf, verbose=False)[0]
        plates = []
        for box in out.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            plates.append((x1, y1, x2, y2, conf))
        return plates
