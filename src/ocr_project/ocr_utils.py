import torch
import torch.nn as nn
from torch.utils.data import Dataset
import pandas as pd
import cv2
import os
import numpy as np
import string

# =========================
# CONFIG (Relative Paths for Project) 
# =========================
IMG_DIR_SYNTHETIC_REAL = "data/synthetic_real/images"
CSV_PATH_SYNTHETIC_REAL = "data/synthetic_real/labels.csv"

IMG_DIR_SYNTHETIC_CHARS = "data/synthetic_chars/images"
CSV_PATH_SYNTHETIC_CHARS = "data/synthetic_chars/labels.csv"

# =========================
# CHARSET
# =========================
characters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
char_to_idx = {c: i + 1 for i, c in enumerate(characters)}
char_to_idx["PAD"] = 0  # 0 is reserved for padding/blank in CTC
idx_to_char = {i: c for c, i in char_to_idx.items()}

VOCAB_SIZE = len(char_to_idx)

# =========================
# PlateDataset Class for synthetic_real data
# =========================
class PlateDataset(Dataset):
    def __init__(self, csv_path=CSV_PATH_SYNTHETIC_REAL, img_dir=IMG_DIR_SYNTHETIC_REAL):
        self.data = pd.read_csv(csv_path)
        self.img_dir = img_dir

    def encode(self, text):
        return [char_to_idx[c] for c in text]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image"])
        label = row["label"]

        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Image not found or unreadable: {img_path}")

        img = cv2.resize(img, (128, 64)) # Standardize input size
        img = img / 255.0  # Normalize pixel values

        img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) # (C, H, W)

        label = torch.tensor(self.encode(label), dtype=torch.long)

        return img, label

# =========================
# CharDataset Class for synthetic_chars data
# =========================
class CharDataset(Dataset):
    def __init__(self, csv_path=CSV_PATH_SYNTHETIC_CHARS, img_dir=IMG_DIR_SYNTHETIC_CHARS):
        self.data = pd.read_csv(csv_path)
        self.img_dir = img_dir

    def encode(self, text):
        return [char_to_idx[c] for c in text]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image"])
        label = row["label"]

        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Image not found or unreadable: {img_path}")

        img = cv2.resize(img, (128, 64)) # Standardize input size
        img = img / 255.0  # Normalize pixel values

        img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) # (C, H, W)

        label = torch.tensor(self.encode(label), dtype=torch.long)

        return img, label

# =========================
# Collate Function for DataLoader
# =========================
def collate_fn(batch):
    imgs, labels = zip(*batch)

    imgs = torch.stack(imgs)
    labels = nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=0)

    return imgs, labels

# =========================
# CTC Decoding Function
# =========================
def decode_ctc_output(output_tensor):
    output_tensor = output_tensor.softmax(2)  # Convert logits to probabilities
    output_tensor = output_tensor.argmax(2)[0]  # Get best character index per timestep

    text = ""
    prev_char_idx = -1

    for char_idx in output_tensor:
        char_idx = int(char_idx)

        # CTC decoding: remove repeats and blanks (0 is PAD/blank)
        if char_idx != prev_char_idx and char_idx != 0:
            text += idx_to_char[char_idx]

        prev_char_idx = char_idx

    return text

if __name__ == '__main__':
    print("OCR Utils loaded.")
    print(f"Vocabulary Size: {VOCAB_SIZE}")
    # Example usage (uncomment to test datasets)
    # dataset = PlateDataset()
    # print(f"PlateDataset size: {len(dataset)}")
    # img, label = dataset[0]
    # print(f"Sample image shape: {img.shape}, label: {label}")

    # char_dataset = CharDataset()
    # print(f"CharDataset size: {len(char_dataset)}")
    # img, label = char_dataset[0]
    # print(f"Sample char image shape: {img.shape}, label: {label}")
