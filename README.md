# AI-Based ANPR System — Requirements & Setup Guide

## System Requirements
- Python 3.10+
- NVIDIA GPU (optional but recommended for real-time inference)
- Tesseract 5.x OCR engine installed system-wide

## Install Python Dependencies

```bash
pip install ultralytics opencv-python pytesseract torch torchvision numpy
```

## Install Tesseract OCR

**Ubuntu / Debian:**
```bash
sudo apt update && sudo apt install tesseract-ocr
```

**macOS (Homebrew):**
```bash
brew install tesseract
```

**Windows:**
Download from: https://github.com/UB-Mannheim/tesseract/wiki

## Project Structure

```
anpr_system/
├── main.py           # Entry point — orchestrates the pipeline
├── detector.py       # YOLOv8 vehicle & plate detection
├── preprocessor.py   # CLAHE, deskew, binarisation
├── ocr_engine.py     # Tesseract / CRNN text extraction
├── database.py       # SQLite violation logging
├── evaluate.py       # Precision, Recall, CRR metrics
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

## Model Weights

| File | Description | Source |
|------|-------------|--------|
| `yolov8n.pt` | COCO vehicle detector | Auto-downloaded by Ultralytics |
| `yolov8n_plate.pt` | Plate detector (fine-tuned) | Train on ANPR dataset |

### Quick-start: skip vehicle stage (detect plates directly)
In `detector.py`, set `PLATE_MODEL_PATH = "yolov8n.pt"` and update `_detect_plates` to filter class 0 only.

## Running the System

```bash
# Process a video file
python main.py --source traffic.mp4 --output result.mp4 --display

# Live webcam
python main.py --source 0 --display

# RTSP camera stream
python main.py --source rtsp://192.168.1.10:554/stream --camera-id CAM_MAIN

# With evaluation
python main.py --source test.mp4 --evaluate ground_truth.csv
```

## CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--source` | `0` | Video file / camera index / RTSP URL |
| `--output` | `output.mp4` | Annotated video output path |
| `--fps` | `5` | Frames per second to process |
| `--conf` | `0.45` | Detection confidence threshold |
| `--db` | `violations.db` | SQLite database path |
| `--camera-id` | `CAM_01` | Camera label stored in DB |
| `--display` | False | Show live preview window |
| `--evaluate` | `` | Ground-truth CSV for metric evaluation |

## Ground Truth CSV Format (for --evaluate)

```csv
frame_number,plate_text
12,MH12AB1234
45,DL3CAM4567
```

## Expected Performance Targets

| Metric | Target |
|--------|--------|
| Plate Detection mAP@0.5 | ≥ 90% |
| Character Recognition Rate (CRR) | ≥ 85% |
| Real-time FPS (GPU) | ≥ 15 FPS |
