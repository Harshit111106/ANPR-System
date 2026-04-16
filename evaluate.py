"""
evaluate.py — Compute and display performance metrics for the ANPR system.

Ground-truth CSV format (one plate per row):
    frame_number,plate_text
    12,MH12AB1234
    45,DL3CAM4567
    ...

Metrics computed
----------------
  Precision         = TP / (TP + FP)
  Recall            = TP / (TP + FN)
  F1 Score          = 2 · P · R / (P + R)
  Accuracy          = (TP + TN) / (TP + TN + FP + FN)
  CRR               = Σ correct_chars / Σ total_chars
  mAP@0.5           = mean average precision (placeholder — requires IoU data)
"""

from __future__ import annotations
import csv
from pathlib import Path
import numpy as np


def _char_recognition_rate(gt_text: str, pred_text: str) -> tuple[int, int]:
    """Return (correct_chars, total_chars) via character-level alignment."""
    gt = gt_text.upper().replace(" ", "")
    pr = pred_text.upper().replace(" ", "")
    total = max(len(gt), len(pr))
    correct = sum(1 for a, b in zip(gt, pr) if a == b)
    return correct, total


class Evaluator:
    """Evaluate ANPR predictions against a ground-truth CSV."""

    def run(self, gt_csv: str, predictions: list[dict]) -> dict:
        """
        Parameters
        ----------
        gt_csv       : path to ground-truth CSV (frame_number, plate_text)
        predictions  : list of {"bbox":..., "conf":..., "text":..., "frame":...}

        Returns
        -------
        dict with metric names → values
        """
        # Load ground truth
        gt: dict[int, str] = {}
        with open(gt_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                gt[int(row["frame_number"])] = row["plate_text"].upper().replace(" ", "")

        # Build prediction map {frame → text}
        pred_map: dict[int, str] = {}
        for p in predictions:
            fn = p.get("frame", 0)
            if fn not in pred_map and p.get("text"):
                pred_map[fn] = p["text"].upper().replace(" ", "")

        # Compute TP / FP / FN
        tp = fp = fn_count = 0
        correct_chars = total_chars = 0

        for frame, gt_text in gt.items():
            if frame in pred_map:
                if pred_map[frame] == gt_text:
                    tp += 1
                else:
                    fp += 1
                cc, tc = _char_recognition_rate(gt_text, pred_map[frame])
                correct_chars += cc
                total_chars += tc
            else:
                fn_count += 1
                total_chars += len(gt_text)

        # Frames predicted but not in GT
        for frame in pred_map:
            if frame not in gt:
                fp += 1

        tn = 0   # TN not meaningful for plate detection in isolation
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn_count) if (tp + fn_count) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        crr       = correct_chars / total_chars if total_chars > 0 else 0.0

        metrics = {
            "TP": tp, "FP": fp, "FN": fn_count,
            "Precision": round(precision, 4),
            "Recall":    round(recall, 4),
            "F1 Score":  round(f1, 4),
            "CRR":       round(crr, 4),
        }

        self._print(metrics)
        return metrics

    @staticmethod
    def _print(m: dict):
        print("\n" + "=" * 46)
        print("  ANPR System — Evaluation Results")
        print("=" * 46)
        for k, v in m.items():
            print(f"  {k:<14} :  {v}")
        print("=" * 46 + "\n")
