import json
import sys
import time
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
import yt_dlp
from torchvision import models

URL = sys.argv[1] if len(sys.argv) > 1 else "https://www.youtube.com/watch?v=EPKWu223XEg"
SLOTS_FILE = "data/slots_collingwood.json"
MODEL = "outputs/best_model_pklot.pt"
USE_SLOTS = list(range(1, 12))     # nomor slot yang dipakai
REF_W, REF_H = 1920, 1080          # ukuran frame saat slot ditandai
EVERY = 2.0                        # detik antar prediksi
VOTE = 3                           # keputusan = suara terbanyak dari N prediksi terakhir
SIZE = 128
SHOW_SCALE = 0.6

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.mobilenet_v3_small()
model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
model.load_state_dict(torch.load(MODEL, map_location=device))
model.to(device).eval()

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
polys_all = json.load(open(SLOTS_FILE))
polys = {i: np.array(polys_all[i - 1], dtype=np.float32) for i in USE_SLOTS}


def open_cap():
    with yt_dlp.YoutubeDL({"quiet": True, "format": "best[height<=1080]/best"}) as ydl:
        info = ydl.extract_info(URL, download=False)
    return cv2.VideoCapture(info["url"])


def predict(frame):
    h, w = frame.shape[:2]
    sx, sy = w / REF_W, h / REF_H
    crops = []
    for i in USE_SLOTS:
        p = polys[i] * [sx, sy]
        x1, y1 = np.floor(p.min(axis=0)).astype(int)
        x2, y2 = np.ceil(p.max(axis=0)).astype(int)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        c = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        c = cv2.resize(c, (SIZE, SIZE)).astype(np.float32) / 255
        crops.append(((c - MEAN) / STD).transpose(2, 0, 1))
    x = torch.from_numpy(np.stack(crops)).to(device)
    with torch.no_grad():
        return torch.softmax(model(x), 1)[:, 1].cpu().numpy()    # peluang "terisi"


cap = open_cap()
hist = {i: deque(maxlen=VOTE) for i in USE_SLOTS}
status = {i: None for i in USE_SLOTS}                           # True = terisi
last = 0.0
while True:
    ok, frame = cap.read()
    if not ok:                                                   # stream putus: sambung ulang
        cap.release()
        time.sleep(2)
        cap = open_cap()
        continue

    if time.time() - last >= EVERY:
        last = time.time()
        for i, p in zip(USE_SLOTS, predict(frame)):
            hist[i].append(p > 0.5)
            status[i] = bool(sum(hist[i]) > len(hist[i]) / 2)
        kosong = sum(1 for s in status.values() if s is False)
        print(f"{time.strftime('%H:%M:%S')}  kosong {kosong} dari {len(USE_SLOTS)}", flush=True)

    h, w = frame.shape[:2]
    sx, sy = w / REF_W, h / REF_H
    for i in USE_SLOTS:
        s = status[i]
        color = (128, 128, 128) if s is None else ((0, 0, 255) if s else (0, 200, 0))
        pts = (polys[i] * [sx, sy]).astype(np.int32)
        cv2.polylines(frame, [pts], True, color, 3)
        cx, cy = pts.mean(axis=0).astype(int)
        cv2.putText(frame, str(i), (cx - 10, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    kosong = sum(1 for s in status.values() if s is False)
    cv2.rectangle(frame, (0, 0), (520, 50), (0, 0, 0), -1)
    cv2.putText(frame, f"Kosong: {kosong} dari {len(USE_SLOTS)}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.imshow("Parkir realtime (q = keluar)", cv2.resize(frame, None, fx=SHOW_SCALE, fy=SHOW_SCALE))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()