import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

NAMA = sys.argv[1] if len(sys.argv) > 1 else "Parking1"      # Parking1 / Parking2 / Parking3
VIDEO = f"assets/{NAMA}.mp4"
REF = f"data/footage_check/{NAMA}/frame_1.jpg"
SLOTS = f"data/slots_{NAMA}.json"
LABELS = f"data/labels_{NAMA}.csv"
MODEL = "outputs/best_model_footage.pt"
OUT = f"outputs/demo_{NAMA}.mp4"
OUT_W = 1920                 # lebar video hasil
SHOW = True                  # tampilkan jendela saat memproses (tekan q untuk berhenti)
PRED_EVERY = 6               # prediksi tiap N frame
ALIGN_EVERY = 2              # luruskan posisi slot tiap N frame
SIZE = 128
SMALL = (1920, 1080)

ALPHA = 0.3                  # penghalusan: makin kecil = makin stabil
T_EMPTY = 0.35               # jadi hijau jika p_terisi < 0.35
T_OCC = 0.65                 # jadi merah jika p_terisi > 0.65

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

ref = cv2.imread(REF)
polys = np.array(json.load(open(SLOTS)), dtype=np.float32)            # (N, 4, 2)
rows = list(csv.DictReader(open(LABELS, newline="")))
if len(rows) != len(polys):
    sys.exit(f"Jumlah slot {len(polys)} tidak sama dengan jumlah label {len(rows)}")
polys = polys[np.array([int(r["label"]) >= 0 for r in rows])]         # buang slot yang diabaikan

model = models.mobilenet_v3_small()
model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
model.load_state_dict(torch.load(MODEL, map_location=device))
model.to(device).eval()

sift = cv2.SIFT_create(3000)
bf = cv2.BFMatcher()


def feats(img):
    return sift.detectAndCompute(cv2.cvtColor(cv2.resize(img, SMALL), cv2.COLOR_BGR2GRAY), None)


k_ref, d_ref = feats(ref)


def align(frame, last):
    k1, d1 = feats(frame)
    if d1 is None or len(k1) < 30:
        return last
    pairs = [m for m in bf.knnMatch(d1, d_ref, k=2) if len(m) == 2]
    good = [a for a, b in pairs if a.distance < 0.7 * b.distance]
    if len(good) < 30:
        return last
    src = np.float32([k_ref[g.trainIdx].pt for g in good])           # posisi di frame acuan
    dst = np.float32([k1[g.queryIdx].pt for g in good])              # posisi di frame sekarang
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
    if M is None:
        return last
    M[:, 2] *= k_scale                                               # kembali ke ukuran asli
    return M


def get_crop(img, poly):
    dst = np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]])
    c = cv2.warpPerspective(img, cv2.getPerspectiveTransform(poly.astype(np.float32), dst), (SIZE, SIZE),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return ((c - MEAN) / STD).transpose(2, 0, 1).copy()


def predict(frame, cur):
    xs = np.stack([get_crop(frame, p) for p in cur])
    out = []
    with torch.no_grad():
        for b in range(0, len(xs), 128):
            logits = model(torch.from_numpy(xs[b:b + 128]).to(device))
            out += torch.softmax(logits, 1)[:, 1].cpu().tolist()
    return np.array(out)                                             # probabilitas terisi (0..1)


cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    sys.exit("Video tidak bisa dibuka: " + VIDEO)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
k_scale = W / SMALL[0]
OUT_H = int(OUT_W * H / W)
sc = OUT_W / W
Path(OUT).parent.mkdir(exist_ok=True)
writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (OUT_W, OUT_H))

M = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)
p_smooth = None
status = None
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % ALIGN_EVERY == 0:
        M = align(frame, M)
    cur = polys @ M[:, :2].T + M[:, 2]
    if status is None or i % PRED_EVERY == 0:
        probs = predict(frame, cur)
        if p_smooth is None:
            p_smooth = probs.copy()
            status = (p_smooth >= 0.5).astype(int)
        else:
            p_smooth = ALPHA * probs + (1 - ALPHA) * p_smooth
            status = np.where(p_smooth > T_OCC, 1, np.where(p_smooth < T_EMPTY, 0, status))
    view = cv2.resize(frame, (OUT_W, OUT_H))
    for p, s in zip(cur, status):
        cv2.polylines(view, [(p * sc).astype(np.int32)], True, (0, 0, 255) if s == 1 else (0, 200, 0), 2)
    cv2.rectangle(view, (0, 0), (560, 64), (0, 0, 0), -1)
    cv2.putText(view, f"Kosong: {int((status == 0).sum())} dari {len(status)}", (12, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
    writer.write(view)
    if SHOW:
        cv2.imshow("demo (q = berhenti)", cv2.resize(view, None, fx=0.6, fy=0.6))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    i += 1
    if i % 100 == 0:
        print("frame", i, flush=True)
cap.release()
writer.release()
cv2.destroyAllWindows()
print("Selesai:", OUT)