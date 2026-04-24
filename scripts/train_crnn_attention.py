import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from ocr_project.ocr_utils import PlateDataset, collate_fn, VOCAB_SIZE
from ocr_project.crnn_models import CRNNWithAttention

# =========================
# CONFIG
# =========================
CSV_PATH = "data/synthetic_real/labels.csv"
IMG_DIR = "data/synthetic_real/images"
MODEL_SAVE_PATH = "models/crnn_with_attention_ocr.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# Training Function
# =========================
def train_crnn_attention_model(epochs=100, batch_size=16, learning_rate=0.0005):

    dataset = PlateDataset(csv_path=CSV_PATH, img_dir=IMG_DIR)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    model = CRNNWithAttention(VOCAB_SIZE).to(DEVICE)

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print(f"Training CRNNWithAttention model on {DEVICE} for {epochs} epochs...")
    for epoch in range(epochs):

        total_loss = 0
        model.train() # Set model to training mode

        for imgs, labels in loader:

            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(imgs)  # (B, T, V)

            outputs = outputs.log_softmax(2)

            T = outputs.size(1) # Sequence length (width from CNN output)

            input_lengths = torch.full(
                (imgs.size(0),),
                T,
                dtype=torch.long
            ).to(DEVICE)

            target_lengths = torch.tensor(
                [len(l[l != 0]) for l in labels], # length of non-padded labels
                dtype=torch.long
            ).to(DEVICE)

            # CTCLoss expects (sequence_length, batch_size, num_classes) for log_probs
            # Permute outputs from (B, T, V) to (T, B, V)
            outputs = outputs.permute(1, 0, 2)

            loss = criterion(outputs, labels, input_lengths, target_lengths)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1} | Loss: {total_loss:.4f}")

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"✅ CRNNWithAttention Model saved successfully as {MODEL_SAVE_PATH}!")

if __name__ == '__main__':
    # Ensure data directories exist relative to the script location
    # These should be created by `generate_synthetic_data.py` first
    if not os.path.exists(IMG_DIR) or not os.path.exists(CSV_PATH):
        print(f"Error: Synthetic data not found. Please run generate_synthetic_data.py first to create '{IMG_DIR}' and '{CSV_PATH}'.")
    else:
        train_crnn_attention_model()
