import torch
import cv2
import os
import numpy as np
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from ocr_project.ocr_utils import VOCAB_SIZE, decode_ctc_output
from ocr_project.crnn_models import CRNN, CRNNWithAttention

# =========================
# CONFIG
# =========================
CRNN_MODEL_PATH = "models/crnn_ocr.pth"
CRNN_ATTENTION_MODEL_PATH = "models/crnn_with_attention_ocr.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# OCR Preprocessing (for real images before model input)
# =========================
def enhance_for_ocr(img_crop):
    # Convert to grayscale
    gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)

    # Denoise with bilateral filter (preserves edges)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)

    # Equalize histogram for contrast enhancement
    gray = cv2.equalizeHist(gray)

    # Sharpen image using a kernel
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharp = cv2.filter2D(gray, -1, kernel)

    # Resize to the input size expected by CRNN (128x64)
    resized = cv2.resize(sharp, (128, 64))
    return resized

# =========================
# Prediction Function
# =========================
def predict_ocr_image(image_path, model_type="CRNN", model_dir=".", device=DEVICE):

    if model_type == "CRNN":
        model_path = os.path.join(model_dir, CRNN_MODEL_PATH)
        model = CRNN(VOCAB_SIZE).to(device)
    elif model_type == "CRNN_ATTENTION":
        model_path = os.path.join(model_dir, CRNN_ATTENTION_MODEL_PATH)
        model = CRNNWithAttention(VOCAB_SIZE).to(device)
    else:
        raise ValueError("model_type must be 'CRNN' or 'CRNN_ATTENTION'")

    if not os.path.exists(model_path):
        print(f"Error: Model weights not found at {model_path}. Please train the model first.")
        return ""

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    img = cv2.imread(image_path)
    if img is None:
        return "Image not found"

    # Ensure 3 channels for CNN input
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # Apply enhancement and resize
    processed_img = enhance_for_ocr(img) # Returns grayscale 128x64
    processed_img_3_channel = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2BGR) # Convert to 3 channel for model input

    # Normalize and convert to tensor
    img_tensor = torch.tensor(processed_img_3_channel / 255.0, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)

    return decode_ctc_output(output)

if __name__ == '__main__':
    # Example usage for testing
    print("Predict OCR script loaded.")
    # Dummy image creation for testing (if you don't have real images yet)
    # dummy_image_path = "dummy_plate.jpg"
    # dummy_img = np.zeros((64, 128, 3), dtype=np.uint8) + 255
    # cv2.putText(dummy_img, "TEST123", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)
    # cv2.imwrite(dummy_image_path, dummy_img)

    # if os.path.exists(dummy_image_path):
    #     print(f"\nPredicting with CRNN: {predict_ocr_image(dummy_image_path, model_type='CRNN', model_dir='.')}")
    #     print(f"Predicting with CRNN_ATTENTION: {predict_ocr_image(dummy_image_path, model_type='CRNN_ATTENTION', model_dir='.')}")
    #     os.remove(dummy_image_path)
    # else:
    #     print("Please provide a test image path.")
