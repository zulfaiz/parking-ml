from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

MODELS = {"CNRPark saja": "outputs/best_model.pt",
          "Setelah fine-tune PKLot": "outputs/best_model_pklot.pt"}
SIZE, BATCH = 128, 64


class DS(Dataset):
    def __init__(self, df, tf):
        self.p, self.y, self.tf = df["path"].tolist(), df["label"].tolist(), tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert("RGB")), self.y[i]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv("data/cnr_clean.csv", dtype={"camera": str}, low_memory=False)
    te = df[df.split == "test"]
    tf = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    dl = DataLoader(DS(te, tf), batch_size=BATCH, num_workers=0)
    print("Data test CNRPark:", len(te))

    for nama, path in MODELS.items():
        m = models.mobilenet_v3_small()
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
        m.load_state_dict(torch.load(path, map_location=device))
        m.to(device).eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, y in dl:
                ps += m(x.to(device)).argmax(1).cpu().tolist()
                ys += y.tolist()
        print(f"{nama}: acc {accuracy_score(ys, ps):.4f} | F1 {f1_score(ys, ps):.4f}")


if __name__ == "__main__":
    main()