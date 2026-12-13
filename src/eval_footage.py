import csv
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torchvision import models

IMG, SLOTS, LABELS = sys.argv[1], sys.argv[2], sys.argv[3]
NAMA = Path(SLOTS).stem.replace("slots_", "")
TORCH_MODELS = {"CNRPark saja": "outputs/best_model.pt",
                "CNRPark + fine-tune PKLot": "outputs/best_model_pklot.pt"}
SVM_FILE = "data/modell/model.p"

img = cv2.imread(IMG)
polys = [np.array(s, dtype=np.float32) for s in json.loads(Path(SLOTS).read_text())]
rows = list(csv.DictReader(open(LABELS, newline="")))
if len(rows) != len(polys):
    sys.exit(f"Jumlah slot ({len(polys)}) tidak sama dengan jumlah label ({len(rows)})")
y_all = np.array([int(r["label"]) for r in rows])
keep = np.where(y_all >= 0)[0]                       # buang slot yang diabaikan (-1)
y = y_all[keep]
print(f"Slot dinilai: {len(keep)} | terisi {(y == 1).sum()} | kosong {(y == 0).sum()} | diabaikan {(y_all < 0).sum()}")
print(f"Pembanding 'selalu terisi': akurasi {(y == 1).mean():.4f}\n")

H, W = img.shape[:2]
crops = []
for i in keep:
    p = polys[i]
    x1, y1 = np.floor(p.min(axis=0)).astype(int)
    x2, y2 = np.ceil(p.max(axis=0)).astype(int)
    crops.append(img[max(0, y1):min(H, y2), max(0, x1):min(W, x2)])

hasil = {}


def report(nama, pred):
    hasil[nama] = pred
    acc = accuracy_score(y, pred)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0], zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    print(f"== {nama}")
    print(f"   akurasi {acc:.4f} | kelas KOSONG: presisi {pr[0]:.3f}  recall {rc[0]:.3f}  F1 {f1[0]:.3f}")
    print(f"   confusion [baris=asli kosong,terisi | kolom=prediksi kosong,terisi]: {cm.tolist()}")
    salah = [int(keep[j]) for j in np.where(pred != y)[0]]
    print(f"   id slot yang salah ({len(salah)}): {salah[:30]}{' ...' if len(salah) > 30 else ''}\n")


# ---- model PyTorch milikmu ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def torch_pred(path):
    m = models.mobilenet_v3_small()
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    m.load_state_dict(torch.load(path, map_location=device))
    m.to(device).eval()
    xs = []
    for c in crops:
        c = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (128, 128)).astype(np.float32) / 255
        xs.append(((c - MEAN) / STD).transpose(2, 0, 1))
    out = []
    with torch.no_grad():
        for b in range(0, len(xs), 64):
            out += m(torch.from_numpy(np.stack(xs[b:b + 64])).to(device)).argmax(1).cpu().tolist()
    return np.array(out)


for nama, path in TORCH_MODELS.items():
    report(nama, torch_pred(path))

# ---- model SVM dari YouTuber (pickle; sudah diperiksa isinya) ----
if Path(SVM_FILE).exists():
    svm = pickle.load(open(SVM_FILE, "rb"))
    nfeat = getattr(svm, "n_features_in_", None)
    print("SVM:", type(svm).__name__, "| jumlah fitur:", nfeat, "| kelas:", getattr(svm, "classes_", None))
    side = int(round((nfeat / 3) ** 0.5)) if nfeat else 0
    if not nfeat or side * side * 3 != nfeat:
        print("Jumlah fitur bukan gambar RGB persegi, bagian SVM dilewati.")
    else:
        print(f"Dugaan: masukan {side}x{side} RGB; kelas 'kosong' diasumsikan = kelas {svm.classes_[0]}\n")
        for nama_w, conv in [("RGB", cv2.COLOR_BGR2RGB), ("BGR apa adanya", None)]:
            X = []
            for c in crops:
                cc = cv2.cvtColor(c, conv) if conv is not None else c
                X.append((cv2.resize(cc, (side, side), interpolation=cv2.INTER_AREA).astype(np.float64) / 255).flatten())
            raw = svm.predict(np.array(X))
            report(f"SVM YouTuber ({nama_w}, {side}x{side})", np.where(raw == svm.classes_[0], 0, 1))

with open(f"outputs/pred_{NAMA}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "label"] + list(hasil))
    for j, i in enumerate(keep):
        w.writerow([int(i), int(y[j])] + [int(hasil[k][j]) for k in hasil])
print(f"Tersimpan: outputs/pred_{NAMA}.csv")