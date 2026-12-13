import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

BASE = Path("data/PKLot")
CROPS = Path("data/PKLot_crops")
START = Path("outputs/best_model.pt")          # model hasil latihan CNRPark
OUT_MODEL = Path("outputs/best_model_pklot.pt")
N = {"train": 20000, "valid": 5000, "test": 30000}
SEED = {"train": 0, "valid": 0, "test": 42}    # test: sama dengan eval_pklot.py
EPOCHS, LR, BATCH, SIZE, MIN_SIDE = 3, 3e-4, 64, 128, 8


def load_slots(split):
    coco = json.loads((BASE / split / "_annotations.coco.json").read_text())
    files = {im["id"]: im["file_name"] for im in coco["images"]}
    rows = []
    for a in coco["annotations"]:
        if a["category_id"] not in (1, 2):
            continue
        x, y, w, h = a["bbox"]
        if w < MIN_SIDE or h < MIN_SIDE:
            continue
        stem = files[a["image_id"]].split("_jpg")[0]
        rows.append(dict(file=files[a["image_id"]], x=x, y=y, w=w, h=h,
                         label=0 if a["category_id"] == 1 else 1, jam=int(stem[11:13])))
    df = pd.DataFrame(rows)
    return df.sample(min(N[split], len(df)), random_state=SEED[split]).reset_index(drop=True)


def make_crops(split):
    csv = CROPS / f"{split}.csv"
    if csv.exists():
        return pd.read_csv(csv)
    (CROPS / split).mkdir(parents=True, exist_ok=True)
    df = load_slots(split)
    df["crop"] = ""
    t0 = time.time()
    for n, (f, g) in enumerate(df.groupby("file"), 1):
        img = Image.open(BASE / split / f).convert("RGB").resize((1280, 720))
        for i, r in g.iterrows():
            box = (max(0, r.x * 2.0), max(0, r.y * 1.125),
                   min(1280, (r.x + r.w) * 2.0), min(720, (r.y + r.h) * 1.125))
            p = CROPS / split / f"{i}.png"
            img.crop(tuple(int(v) for v in box)).resize((SIZE, SIZE)).save(p, compress_level=1)
            df.at[i, "crop"] = str(p)
        if n % 200 == 0:
            print(f"  [{split}] {n} gambar diproses, {time.time() - t0:.0f} dtk", flush=True)
    df.to_csv(csv, index=False)
    return df


class DS(Dataset):
    def __init__(self, df, tf):
        self.p, self.y, self.tf = df["crop"].tolist(), df["label"].tolist(), tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert("RGB")), self.y[i]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    tr, va, te = make_crops("train"), make_crops("valid"), make_crops("test")
    print("train:", len(tr), "| valid:", len(va), "| test:", len(te))

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tf_tr = transforms.Compose([transforms.ColorJitter(0.3, 0.3), transforms.RandomHorizontalFlip(),
                                transforms.ToTensor(), norm])
    tf_ev = transforms.Compose([transforms.ToTensor(), norm])
    dl_tr = DataLoader(DS(tr, tf_tr), batch_size=BATCH, shuffle=True, num_workers=0)
    dl_va = DataLoader(DS(va, tf_ev), batch_size=BATCH, num_workers=0)
    dl_te = DataLoader(DS(te, tf_ev), batch_size=BATCH, num_workers=0)

    model = models.mobilenet_v3_small()
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    model.load_state_dict(torch.load(START, map_location=device))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    def predict(dl):
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, y in dl:
                ps += model(x.to(device)).argmax(1).cpu().tolist()
                ys += y.tolist()
        return ys, ps

    best = 0.0
    for ep in range(1, EPOCHS + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in dl_tr:
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            tot += loss.item()
        ys, ps = predict(dl_va)
        f1 = f1_score(ys, ps)
        print(f"Epoch {ep}/{EPOCHS} | loss {tot / len(dl_tr):.4f} | valid acc "
              f"{accuracy_score(ys, ps):.4f} | valid F1 {f1:.4f} | {time.time() - t0:.0f} dtk", flush=True)
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), OUT_MODEL)
            print("  -> model terbaik disimpan", flush=True)

    model.load_state_dict(torch.load(OUT_MODEL, map_location=device))
    ys, ps = predict(dl_te)
    print("\n=== TEST PKLOT SETELAH FINE-TUNE (30.000 slot yang sama dengan uji sebelumnya) ===")
    print({"acc": round(accuracy_score(ys, ps), 4), "prec": round(precision_score(ys, ps), 4),
           "rec": round(recall_score(ys, ps), 4), "f1": round(f1_score(ys, ps), 4)})
    print("Confusion matrix [baris=asli, kolom=prediksi] (0=empty, 1=occupied):\n",
          confusion_matrix(ys, ps))


if __name__ == "__main__":
    main()