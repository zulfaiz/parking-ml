import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# ---------- Pengaturan ----------
CSV = "data/cnr_clean.csv"
EPOCHS = 5
BATCH = 64
NUM_WORKERS = 0        # turunkan ke 0 jika RAM penuh
IMG_SIZE = 128
OUT = Path("outputs")


class PatchDS(Dataset):
    def __init__(self, df, tf):
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self.labels[i]


def main():
    OUT.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tf_train = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), norm,
    ])
    tf_eval = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(), norm,
    ])

    df = pd.read_csv(CSV, dtype={"camera": str}, low_memory=False)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    print("train:", len(tr), "| val:", len(va), "| test (belum dipakai):", (df.split == "test").sum())

    dl_tr = DataLoader(PatchDS(tr, tf_train), batch_size=BATCH, shuffle=True,
                       num_workers=NUM_WORKERS, pin_memory=True,
                       persistent_workers=NUM_WORKERS > 0)
    dl_va = DataLoader(PatchDS(va, tf_eval), batch_size=BATCH, shuffle=False,
                       num_workers=NUM_WORKERS, pin_memory=True,
                       persistent_workers=NUM_WORKERS > 0)

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    model = model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    def evaluate(dl):
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, y in dl:
                p = model(x.to(device)).argmax(1).cpu()
                ys += y.tolist()
                ps += p.tolist()
        return accuracy_score(ys, ps), f1_score(ys, ps)

    best_f1 = 0.0
    for ep in range(1, EPOCHS + 1):
        model.train()
        t0, total = time.time(), 0.0
        for i, (x, y) in enumerate(dl_tr, 1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item()
            if i % 200 == 0:
                print(f"  epoch {ep} batch {i}/{len(dl_tr)} loss {total / i:.4f}", flush=True)
        acc, f1 = evaluate(dl_va)
        print(f"Epoch {ep}/{EPOCHS} | loss {total / len(dl_tr):.4f} | "
              f"val acc {acc:.4f} | val F1 {f1:.4f} | {time.time() - t0:.0f} dtk", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), OUT / "best_model.pt")
            print("  -> model terbaik disimpan", flush=True)

    print("Selesai. Val F1 terbaik:", round(best_f1, 4))


if __name__ == "__main__":
    main()