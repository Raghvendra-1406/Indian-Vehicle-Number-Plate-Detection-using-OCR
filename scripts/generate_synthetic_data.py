import cv2
import numpy as np
import random
import string
from PIL import Image, ImageDraw, ImageFont
import os
from tqdm import tqdm

# =========================
# CONFIG
# =========================
SAVE_DIR_REAL = "data/synthetic_real/images"
SAVE_LBL_PATH_REAL = "data/synthetic_real/labels.csv"

SAVE_DIR_CHARS = "data/synthetic_chars/images"
SAVE_LBL_PATH_CHARS = "data/synthetic_chars/labels.csv"

states = ["MH", "KA", "DL", "TN", "GJ", "UP", "RJ", "WB"]
CHARACTERS_FOR_OCR = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Robust Font Loading (from notebook)
try:
    FONT_PATH_PLATE = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 36)
    FONT_PATH_CHAR = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 30)
except IOError:
    print("LiberationMono-Regular.ttf not found, using default font.")
    FONT_PATH_PLATE = ImageFont.load_default()
    FONT_PATH_CHAR = ImageFont.load_default()

# =========================
# Functions for Plate Data Generation
# =========================
def generate_plate():
    state = random.choice(states)
    num1 = str(random.randint(10, 99)).zfill(2)
    letters = "".join(random.choices(string.ascii_uppercase, k=2))
    numbers = str(random.randint(1000, 9999)).zfill(4)
    return state + num1 + letters + numbers

def create_realistic_plate(text):
    img = Image.new("RGB", (220, 70), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    text_width, text_height = draw.textbbox((0,0), text, font=FONT_PATH_PLATE)[2:]
    x_pos = (220 - text_width) / 2
    y_pos = (70 - text_height) / 2

    draw.text((x_pos, y_pos), text, font=FONT_PATH_PLATE, fill=(0, 0, 0))

    img = np.array(img)

    h, w = img.shape[:2]

    pts1 = np.float32([[0,0],[w,0],[0,h],[w,h]])
    pts2 = np.float32([
        [random.randint(0,10), random.randint(0,10)],
        [w-random.randint(0,10), random.randint(0,10)],
        [random.randint(0,10), h-random.randint(0,10)],
        [w-random.randint(0,10), h-random.randint(0,10)]
    ])
    M = cv2.getPerspectiveTransform(pts1, pts2)
    img = cv2.warpPerspective(img, M, (w,h), borderValue=(255,255,255))

    if random.random() > 0.3:
        k = random.choice([3,5])
        img = cv2.GaussianBlur(img, (k,k), 0)

    noise = np.random.randint(0, 30, img.shape, dtype='uint8')
    img = cv2.add(img, noise)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[...,2] = np.clip(hsv[...,2] * random.uniform(0.6, 1.4), 0, 255)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return img

def generate_synthetic_plate_dataset(n=5000):

    os.makedirs(SAVE_DIR_REAL, exist_ok=True)
    labels = []

    print(f"\nGenerating {n} synthetic number plate images...")
    for i in tqdm(range(n), desc="Generating plate images"):
        plate = generate_plate()
        img = create_realistic_plate(plate)

        name = f"{plate}_{i}.jpg"
        path = os.path.join(SAVE_DIR_REAL, name)

        cv2.imwrite(path, img)

        labels.append(f"{name},{plate}")

    with open(SAVE_LBL_PATH_REAL, "w") as f:
        f.write("image,label\n")
        f.write("\n".join(labels))

    print(f"\n✅ Done generating {n} synthetic number plate dataset at '{SAVE_DIR_REAL}'!")

# =========================
# Functions for Character Data Generation
# =========================
def generate_char():
    return random.choice(CHARACTERS_FOR_OCR)

def create_realistic_char_image(char):
    img = Image.new("RGB", (50, 50), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    text_width, text_height = draw.textbbox((0,0), char, font=FONT_PATH_CHAR)[2:]
    x_pos = (50 - text_width) / 2
    y_pos = (50 - text_height) / 2

    draw.text((x_pos, y_pos), char, font=FONT_PATH_CHAR, fill=(0, 0, 0))

    img = np.array(img)

    h, w = img.shape[:2]

    pts1 = np.float32([[0,0],[w,0],[0,h],[w,h]])
    pts2 = np.float32([
        [random.randint(0,2), random.randint(0,2)],
        [w-random.randint(0,2), random.randint(0,2)],
        [random.randint(0,2), h-random.randint(0,2)],
        [w-random.randint(0,2), h-random.randint(0,2)]
    ])
    M = cv2.getPerspectiveTransform(pts1, pts2)
    img = cv2.warpPerspective(img, M, (w,h), borderValue=(255,255,255))

    if random.random() > 0.3:
        k = random.choice([3])
        img = cv2.GaussianBlur(img, (k,k), 0)

    noise = np.random.randint(0, 20, img.shape, dtype='uint8')
    img = cv2.add(img, noise)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[...,2] = np.clip(hsv[...,2] * random.uniform(0.7, 1.3), 0, 255)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return img

def generate_synthetic_char_dataset(n=50000):
    os.makedirs(SAVE_DIR_CHARS, exist_ok=True)
    labels = []

    print(f"\nGenerating {n} synthetic character images...")
    for i in tqdm(range(n), desc="Generating character images"):
        char = generate_char()
        img = create_realistic_char_image(char)

        name = f"char_{char}_{i}.jpg"
        path = os.path.join(SAVE_DIR_CHARS, name)

        cv2.imwrite(path, img)

        labels.append(f"{name},{char}")

    with open(SAVE_LBL_PATH_CHARS, "w") as f:
        f.write("image,label\n")
        f.write("\n".join(labels))

    print(f"\n✅ Done generating {n} synthetic character dataset at '{SAVE_DIR_CHARS}'!")

if __name__ == '__main__':
    os.chdir(PROJECT_ROOT)
    # Ensure base data directories exist relative to the script location
    os.makedirs(os.path.join("data", "synthetic_real"), exist_ok=True)
    os.makedirs(os.path.join("data", "synthetic_chars"), exist_ok=True)

    generate_synthetic_plate_dataset(n=5000)
    generate_synthetic_char_dataset(n=50000)
