from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CSV = "data/cnr_clean.csv"
IMG_SIZE = 128
BATCH = 64
OUT = Path("outputs")


class PatchDS(Dataset):
    def __init__(self, df, tf):
        self.paths, self.labels, self.tf = df["path"].tolist(), df["label"].tolist(), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


def metrics(y, p):
    return {
        "n": len(y),
        "acc": accuracy_score(y, p),
        "prec": precision_score(y, p, zero_division=0),
        "rec": recall_score(y, p, zero_division=0),
        "f1": f1_score(y, p, zero_division=0),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    df = pd.read_csv(CSV, dtype={"camera": str}, low_memory=False)
    te = df[df.split == "test"].reset_index(drop=True)
    print("Jumlah data test:", len(te))

    model = models.mobilenet_v3_small()
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    model.load_state_dict(torch.load(OUT / "best_model.pt", map_location=device))
    model.to(device).eval()

    dl = DataLoader(PatchDS(te, tf), batch_size=BATCH, shuffle=False, num_workers=0)
    preds, confs = [], []
    with torch.no_grad():
        for x, _ in dl:
            prob = torch.softmax(model(x.to(device)), 1).cpu()
            preds += prob.argmax(1).tolist()
            confs += prob.max(1).values.tolist()
    te["pred"], te["conf"] = preds, confs
    te["benar"] = te["pred"] == te["label"]
    te.to_csv(OUT / "test_predictions.csv", index=False)

    # ---- Metrik keseluruhan ----
    m = metrics(te.label, te.pred)
    print("\n=== TEST KESELURUHAN ===")
    print({k: round(v, 4) if k != "n" else v for k, v in m.items()})
    cm = confusion_matrix(te.label, te.pred)
    print("Confusion matrix [baris=asli, kolom=prediksi] (0=free, 1=busy):\n", cm)

    # ---- Per kelompok: kapan model gagal ----
    rows = []
    for kolom in ["weather", "camera", "dataset", "date"]:
        for nilai, g in te.groupby(kolom):
            r = metrics(g.label, g.pred)
            r.update(kelompok=kolom, nilai=nilai, salah=int((~g.benar).sum()))
            rows.append(r)
    tabel = pd.DataFrame(rows)[["kelompok", "nilai", "n", "salah", "acc", "prec", "rec", "f1"]]
    tabel.to_csv(OUT / "breakdown.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print("\n=== BREAKDOWN (urut akurasi terendah) ===")
        print(tabel.sort_values("acc").to_string(index=False))

    # ---- Gambar confusion matrix ----
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center")
    ax.set_xticks([0, 1], ["free", "busy"]); ax.set_yticks([0, 1], ["free", "busy"])
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Asli"); ax.set_title("Confusion matrix (test)")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close(fig)

    # ---- Contoh kesalahan paling "yakin" ----
    salah = te[~te.benar].sort_values("conf", ascending=False).head(16)
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for ax, (_, r) in zip(axes.ravel(), salah.iterrows()):
        ax.imshow(Image.open(r.path)); ax.axis("off")
        ax.set_title(f"asli={'busy' if r.label else 'free'} pred={'busy' if r.pred else 'free'}\n"
                     f"{r.weather} cam{r.camera} ({r.conf:.2f})", fontsize=8)
    for ax in axes.ravel()[len(salah):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "contoh_kesalahan.png", dpi=150); plt.close(fig)
    print("\nTersimpan di outputs/: test_predictions.csv, breakdown.csv, "
          "confusion_matrix.png, contoh_kesalahan.png")


if __name__ == "__main__":
    main()