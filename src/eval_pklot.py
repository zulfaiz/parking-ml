import json
import random
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path("data/PKLot/test")
MODEL = Path("outputs/best_model.pt")
OUT = Path("outputs")
N_SAMPLE = 30000        # jumlah slot yang diuji (acak)
UNSTRETCH = True        # kembalikan 640x640 ke rasio asli 1280x720 sebelum memotong
IMG_SIZE = 128
BATCH = 64
MIN_SIDE = 8            # buang kotak yang terlalu kecil


class CropDS(Dataset):
    def __init__(self, df, tf):
        self.df, self.tf = df.reset_index(drop=True), tf
        self._last = (None, None)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        if self._last[0] != r.file:
            img = Image.open(ROOT / r.file).convert("RGB")
            if UNSTRETCH:
                img = img.resize((1280, 720))
            self._last = (r.file, img)
        img = self._last[1]
        sx, sy = (2.0, 1.125) if UNSTRETCH else (1.0, 1.0)
        box = (max(0, r.x * sx), max(0, r.y * sy),
               min(img.width, (r.x + r.w) * sx), min(img.height, (r.y + r.h) * sy))
        return self.tf(img.crop(tuple(int(v) for v in box))), int(r.label)


def ringkas(y, p):
    return dict(n=len(y), salah=int((y != p).sum()),
                acc=accuracy_score(y, p), prec=precision_score(y, p, zero_division=0),
                rec=recall_score(y, p, zero_division=0), f1=f1_score(y, p, zero_division=0))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    coco = json.loads((ROOT / "_annotations.coco.json").read_text())
    files = {im["id"]: im["file_name"] for im in coco["images"]}
    rows = []
    for a in coco["annotations"]:
        if a["category_id"] not in (1, 2):        # 0 = supercategory, dilewati
            continue
        x, y, w, h = a["bbox"]
        if w < MIN_SIDE or h < MIN_SIDE:
            continue
        f = files[a["image_id"]]
        stem = f.split("_jpg")[0]                 # 2012-11-06_13_43_31
        rows.append(dict(file=f, x=x, y=y, w=w, h=h,
                         label=0 if a["category_id"] == 1 else 1,   # 0=empty, 1=occupied
                         bulan=stem[:7], jam=int(stem[11:13])))
    df = pd.DataFrame(rows)
    print("Total slot di split test:", len(df), "| gambar:", df.file.nunique())
    print("Proporsi occupied:", round(df.label.mean(), 3))

    if len(df) > N_SAMPLE:
        df = df.sample(N_SAMPLE, random_state=42)
    df = df.sort_values("file").reset_index(drop=True)
    print("Slot diuji:", len(df), "| UNSTRETCH =", UNSTRETCH)

    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    model = models.mobilenet_v3_small()
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    model.load_state_dict(torch.load(MODEL, map_location=device))
    model.to(device).eval()

    dl = DataLoader(CropDS(df, tf), batch_size=BATCH, shuffle=False, num_workers=0)
    preds, confs = [], []
    with torch.no_grad():
        for x, _ in dl:
            prob = torch.softmax(model(x.to(device)), 1).cpu()
            preds += prob.argmax(1).tolist()
            confs += prob.max(1).values.tolist()
    df["pred"], df["conf"] = preds, confs
    df["benar"] = df.pred == df.label
    df.to_csv(OUT / f"pklot_predictions_unstretch{int(UNSTRETCH)}.csv", index=False)

    m = ringkas(df.label, df.pred)
    print("\n=== PKLOT (tanpa melatih ulang) ===")
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})
    print("Confusion matrix [baris=asli, kolom=prediksi] (0=empty, 1=occupied):\n",
          confusion_matrix(df.label, df.pred))

    df["ukuran"] = pd.qcut(df.w * df.h, 4, labels=["Q1 terkecil", "Q2", "Q3", "Q4 terbesar"])
    df["rentang_jam"] = pd.cut(df.jam, [-1, 8, 11, 14, 17, 24],
                               labels=["<=08", "09-11", "12-14", "15-17", ">=18"])
    tabel = []
    for kolom in ["bulan", "rentang_jam", "ukuran"]:
        for nilai, g in df.groupby(kolom, observed=True):
            r = ringkas(g.label, g.pred)
            r.update(kelompok=kolom, nilai=str(nilai))
            tabel.append(r)
    tabel = pd.DataFrame(tabel)[["kelompok", "nilai", "n", "salah", "acc", "prec", "rec", "f1"]]
    tabel.to_csv(OUT / "pklot_breakdown.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print("\n=== BREAKDOWN ===")
        print(tabel.to_string(index=False))


if __name__ == "__main__":
    main()