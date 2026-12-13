import json
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yt_dlp
from torchvision import models

URL = sys.argv[1] if len(sys.argv) > 1 else "https://www.youtube.com/watch?v=EPKWu223XEg"
SLOTS_FILE = "data/slots_collingwood.json"
MODEL = "outputs/best_model_pklot.pt"
USE_SLOTS = list(range(1, 12))
UP = 0.6                      # perluasan ke atas, sebagai pecahan tinggi kotak
PAD = 0.1                     # tambahan kiri-kanan
SIZE = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.mobilenet_v3_small()
model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
model.load_state_dict(torch.load(MODEL, map_location=device))
model.to(device).eval()
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

with yt_dlp.YoutubeDL({"quiet": True, "format": "best[height<=1080]/best"}) as ydl:
    info = ydl.extract_info(URL, download=False)
cap = cv2.VideoCapture(info["url"])
for _ in range(5):
    ok, frame = cap.read()
cap.release()
if not ok:
    sys.exit("Gagal membaca frame")
cv2.imwrite("outputs/debug_frame.jpg", frame)

h, w = frame.shape[:2]
sx, sy = w / 1920, h / 1080
polys = json.load(open(SLOTS_FILE))


def box(i, up, pad):
    p = np.array(polys[i - 1], dtype=np.float32) * [sx, sy]
    x1, y1 = p.min(axis=0)
    x2, y2 = p.max(axis=0)
    bw, bh = x2 - x1, y2 - y1
    return (max(0, int(x1 - pad * bw)), max(0, int(y1 - up * bh)),
            min(w, int(x2 + pad * bw)), min(h, int(y2)))


def prob(img_bgr):
    c = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    c = cv2.resize(c, (SIZE, SIZE)).astype(np.float32) / 255
    x = torch.from_numpy(((c - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        return torch.softmax(model(x), 1)[0, 1].item()


fig, axes = plt.subplots(2, len(USE_SLOTS), figsize=(2.2 * len(USE_SLOTS), 5.2))
for col, i in enumerate(USE_SLOTS):
    for row, (nama, up, pad) in enumerate([("asli", 0, 0), ("naik", UP, PAD)]):
        x1, y1, x2, y2 = box(i, up, pad)
        crop = frame[y1:y2, x1:x2]
        axes[row, col].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        axes[row, col].set_title(f"slot {i} {nama}\nP(terisi)={prob(crop):.2f}", fontsize=8)
        axes[row, col].axis("off")
fig.tight_layout()
fig.savefig("outputs/debug_crops.png", dpi=110)
print("Tersimpan: outputs/debug_crops.png dan outputs/debug_frame.jpg")