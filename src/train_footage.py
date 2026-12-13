import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torchvision import models

LOTS = {n: (f"data/footage_check/{n}/frame_1.jpg", f"data/slots_{n}.json", f"data/labels_{n}.csv")
        for n in ("Parking1", "Parking2", "Parking3")}
START = "outputs/best_model_pklot.pt"
OUT_MODEL = "outputs/best_model_footage.pt"
EPOCHS, LR, BATCH, SIZE = 15, 2e-4, 32, 128

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

lots = {}
for nama, (img_p, slot_p, lab_p) in LOTS.items():
    if not (Path(img_p).exists() and Path(slot_p).exists() and Path(lab_p).exists()):
        print("Dilewati (belum lengkap):", nama)
        continue
    img = cv2.imread(img_p)
    polys = [np.array(s, dtype=np.float32) for s in json.loads(Path(slot_p).read_text())]
    rows = list(csv.DictReader(open(lab_p, newline="")))
    if len(rows) != len(polys):
        raise SystemExit(f"{nama}: jumlah slot {len(polys)} tidak sama dengan jumlah label {len(rows)}")
    lots[nama] = [(img, p, int(r["label"])) for p, r in zip(polys, rows) if int(r["label"]) >= 0]
    ys = [l for *_, l in lots[nama]]
    print(f"{nama}: {len(ys)} slot dinilai | kosong {ys.count(0)} | terisi {ys.count(1)}")
if len(lots) < 2:
    raise SystemExit("Butuh minimal 2 lahan yang sudah berlabel.")


def get_crop(img, poly, jitter):
    p = poly.astype(np.float32).copy()
    if jitter:                                       # meniru drone yang sedikit bergeser
        ukuran = max(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[3] - p[0]))
        p += np.random.uniform(-0.08, 0.08, p.shape).astype(np.float32) * ukuran
    dst = np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]])
    c = cv2.warpPerspective(img, cv2.getPerspectiveTransform(p, dst), (SIZE, SIZE),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    if jitter:
        if random.random() < .5:
            c = c[:, ::-1]
        if random.random() < .5:
            c = c[::-1]
        c = np.clip(c * random.uniform(.8, 1.2) + random.uniform(-.08, .08), 0, 1)
    return ((c - MEAN) / STD).transpose(2, 0, 1).copy()


def make_model():
    m = models.mobilenet_v3_small()
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    m.load_state_dict(torch.load(START, map_location=device))
    return m.to(device)


def predict(m, items):
    m.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(items), 64):
            x = torch.from_numpy(np.stack([get_crop(i, p, False) for i, p, _ in items[b:b + 64]])).to(device)
            out += m(x).argmax(1).cpu().tolist()
    return np.array(out)


def train(items):
    items = list(items)
    m = make_model()
    cnt = np.bincount([l for *_, l in items], minlength=2).astype(float)
    w = torch.tensor(cnt.sum() / (2 * np.maximum(cnt, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=w)          # kelas kosong yang jarang diberi bobot lebih
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    for _ in range(EPOCHS):
        m.train()
        random.shuffle(items)
        for b in range(0, len(items), BATCH):
            batch = items[b:b + BATCH]
            if len(batch) < 2:
                continue
            x = torch.from_numpy(np.stack([get_crop(i, p, True) for i, p, _ in batch])).to(device)
            y = torch.tensor([l for *_, l in batch], device=device)
            opt.zero_grad()
            loss_fn(m(x), y).backward()
            opt.step()
    return m


def report(nama, y, pred):
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0], zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    print(f"  {nama}: akurasi {accuracy_score(y, pred):.3f} | KOSONG (n={int((y == 0).sum())}): "
          f"presisi {pr[0]:.2f} recall {rc[0]:.2f} F1 {f1[0]:.2f} | "
          f"[[kosong benar, kosong salah], [terisi salah, terisi benar]] {cm.tolist()}", flush=True)


print("\n=== Tinggalkan satu lahan ===", flush=True)
for held in lots:
    tr = [it for n, its in lots.items() if n != held for it in its]
    te = lots[held]
    y = np.array([l for *_, l in te])
    print(f"Diuji di {held} (dilatih di {', '.join(n for n in lots if n != held)}):", flush=True)
    report("sebelum dilatih", y, predict(make_model(), te))
    report("sesudah dilatih", y, predict(train(tr), te))

semua = [it for its in lots.values() for it in its]
torch.save(train(semua).state_dict(), OUT_MODEL)
print("\nModel akhir (semua lahan) tersimpan:", OUT_MODEL)