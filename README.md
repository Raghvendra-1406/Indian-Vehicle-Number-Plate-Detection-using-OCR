# OCR Project: Number Plate Recognition

This repository contains OCR training and inference code for vehicle number plates using CRNN-based models.

## Overview

- OCR model options:
  - CRNN (`CRNN`)
  - CRNN with self-attention (`CRNNWithAttention`)
- Synthetic data generator for plate-level and character-level training samples
- Training scripts for both OCR architectures
- Inference utilities with OCR-focused image enhancement

## Repository Structure

```text
.
├── docs/
│   └── PROJECT_STRUCTURE.md
├── models/
│   ├── crnn_ocr.pth
│   └── yolov8n_plate_detector.pt
├── scripts/
│   ├── generate_synthetic_data.py
│   ├── predict_ocr.py
│   ├── train_crnn.py
│   └── train_crnn_attention.py
├── src/
│   └── ocr_project/
│       ├── __init__.py
│       ├── crnn_models.py
│       └── ocr_utils.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

Main packages:

- torch
- torchvision
- numpy
- pandas
- opencv-python
- Pillow
- tqdm

## Data Generation

Generate synthetic number plate and character datasets:

```bash
python scripts/generate_synthetic_data.py
```

Generated files are created under:

- `data/synthetic_real/`
- `data/synthetic_chars/`

These folders are intentionally ignored by Git.

## Training

Run from repository root.

Train CRNN:

```bash
python scripts/train_crnn.py
```

Train CRNN with attention:

```bash
python scripts/train_crnn_attention.py
```

Saved checkpoints:

- `models/crnn_ocr.pth`
- `models/crnn_with_attention_ocr.pth`

## Inference

The file `scripts/predict_ocr.py` defines `predict_ocr_image(...)`.
It currently does not parse command-line arguments by default.

Use it from a Python snippet:

```bash
python -c "from scripts.predict_ocr import predict_ocr_image; print(predict_ocr_image('path/to/image.jpg', model_type='CRNN', model_dir='.'))"
```

For attention model:

```bash
python -c "from scripts.predict_ocr import predict_ocr_image; print(predict_ocr_image('path/to/image.jpg', model_type='CRNN_ATTENTION', model_dir='.'))"
```

## GitHub Upload Notes

Ignored from GitHub (already configured in `.gitignore`):

- Synthetic/generated datasets (`data/`, `dataset/`, `synthetic_data/`, `generated_data/`)
- Runtime outputs (`*.pdf`, including `Outputs.pdf`)
- Local archives (`*.zip`, including `OCR Project.zip`)
- Training artifacts (`runs/`, `checkpoints/`, `logs/`)

Push steps:

```bash
git add .
git status
git commit -m "Restructure OCR project and update README"
git branch -M main
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```

## Notes

- The code auto-selects CUDA when available; otherwise it uses CPU.
- In `scripts/generate_synthetic_data.py`, Linux font paths are attempted first and fallback to default font if unavailable.
- `models/yolov8n_plate_detector.pt` is included in `models/` for detection pipeline use, while OCR training/inference scripts use CRNN model weights.
