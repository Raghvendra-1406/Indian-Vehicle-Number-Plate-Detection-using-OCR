# Project Structure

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

## Notes

- Synthetic data and local outputs are excluded via `.gitignore`.
- Keep trained weights in `models/`.
- Run scripts from repository root.
