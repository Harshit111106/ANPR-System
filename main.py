"""
AI-Based Automatic Number Plate Recognition (ANPR) System
for Traffic Violation Monitoring

Main orchestrator — runs the end-to-end pipeline on a video file or camera.

Usage:
    python main.py --source video.mp4 --output output.mp4
    python main.py --source 0              # webcam
    python main.py --source rtsp://...     # IP camera

Dependencies:
    pip install ultralytics opencv-python pytesseract torch torchvision
    sudo apt install tesseract-ocr          # Linux
    # or brew install tesseract             # macOS
"""

import argparse
import cv2
import time
from pathlib import Path

from detector import PlateDetector
from preprocessor import PlatePreprocessor
from ocr_engine import OCREngine
from database import ViolationDB
from evaluate import Evaluator


def draw_overlay(frame, plates):
    """Draw bounding boxes and plate text onto the frame."""
    for plate in plates:
        x1, y1, x2, y2 = plate["bbox"]
        text = plate.get("text", "")
        conf = plate.get("conf", 0.0)
        color = (0, 200, 0) if text else (0, 100, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{text}  [{conf:.2f}]" if text else f"plate [{conf:.2f}]"
        cv2.putText(
            frame, label,
            (x1, max(y1 - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2,
        )
    return frame


def parse_args():
    parser = argparse.ArgumentParser(description="ANPR Traffic Violation Monitor")
    parser.add_argument("--source", default="0", help="Video file / camera index / RTSP URL")
    parser.add_argument("--output", default="output.mp4", help="Annotated output video path")
    parser.add_argument("--fps", type=int, default=5, help="Frames per second to process")
    parser.add_argument("--conf", type=float, default=0.45, help="Detection confidence threshold")
    parser.add_argument("--db", default="violations.db", help="SQLite database file")
    parser.add_argument("--camera-id", default="CAM_01", help="Camera identifier for DB logs")
    parser.add_argument("--display", action="store_true", help="Show live preview window")
    parser.add_argument("--evaluate", default="", help="Path to ground-truth CSV for evaluation")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Initialise modules ────────────────────────────────────────────────────
    detector = PlateDetector(conf_threshold=args.conf)
    preprocessor = PlatePreprocessor()
    ocr = OCREngine()
    db = ViolationDB(args.db)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    skip = max(1, round(orig_fps / args.fps))   # process every Nth frame

    writer = cv2.VideoWriter(
        args.output,
        cv2.VideoWriter_fourcc(*"mp4v"),
        orig_fps,
        (frame_w, frame_h),
    )

    frame_idx = 0
    predictions = []   # collected for optional evaluation

    print(f"[ANPR] Source  : {args.source}")
    print(f"[ANPR] Output  : {args.output}")
    print(f"[ANPR] DB      : {args.db}")
    print(f"[ANPR] Process : every {skip} frame(s)  (~{args.fps} fps)\n")

    t_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        annotated = frame.copy()

        if frame_idx % skip == 0:
            # 1. Detect plates
            detections = detector.detect(frame)

            plates = []
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                conf = det["conf"]

                # 2. Crop & pre-process
                crop = frame[y1:y2, x1:x2]
                processed = preprocessor.process(crop)

                # 3. OCR
                plate_text = ocr.extract(processed)

                record = {
                    "bbox": (x1, y1, x2, y2),
                    "conf": conf,
                    "text": plate_text,
                }
                plates.append(record)
                predictions.append(record)

                # 4. Log to DB
                if plate_text:
                    db.insert(
                        camera_id=args.camera_id,
                        plate_text=plate_text,
                        confidence=conf,
                        frame_number=frame_idx,
                    )

            annotated = draw_overlay(annotated, plates)

        writer.write(annotated)

        if args.display:
            cv2.imshow("ANPR — Traffic Monitor", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    # ── Teardown ──────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    total = db.count()
    print(f"\n[ANPR] Processed {frame_idx} frames in {elapsed:.1f}s")
    print(f"[ANPR] Violations logged: {total}")
    print(f"[ANPR] Annotated video  : {args.output}")

    # Optional evaluation
    if args.evaluate and Path(args.evaluate).exists():
        ev = Evaluator()
        ev.run(args.evaluate, predictions)


if __name__ == "__main__":
    main()
