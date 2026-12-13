import os
import random
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Users\faizz\parking-ml\data\CNRPark")
random.seed(42)

df = pd.read_csv(ROOT / "CNRParkEXT.csv", dtype={"camera": str}, low_memory=False)

# 1. Normalisasi kamera: "01" -> "1"; A/B tetap
df["camera"] = df["camera"].str.strip().str.lstrip("0")
df["dataset"] = df["camera"].map(lambda c: "CNRPark" if c in ("A", "B") else "EXT")

# 2. Petakan image_url ke path asli di disk
def to_path(url):
    if url.startswith("CNR-EXT/"):
        return str(ROOT / "CNR-EXT-Patches-150x150" / url[len("CNR-EXT/"):])
    if url.startswith("CNRPark/"):
        return str(ROOT / "CNRPark-Patches-150x150" / url[len("CNRPark/"):])
    return url

df["path"] = df["image_url"].map(to_path)
df["exists"] = df["path"].map(os.path.exists)
print("File ada:", df["exists"].sum(), "| hilang:", (~df["exists"]).sum())
if (~df["exists"]).any():
    print("Contoh path hilang:")
    print(df.loc[~df["exists"], "path"].head(5).to_string(index=False))

df = df[df["exists"]].copy()

# 3. Split per hari, dikelompokkan per cuaca supaya tiap cuaca ada di semua split
df["date"] = df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2) + "-" + df["day"].astype(str).str.zfill(2)
day_split = {}
for w, g in df.groupby("weather"):
    days = sorted(g["date"].unique())
    random.shuffle(days)
    n = len(days)
    n_test = max(1, round(n * 0.2))
    n_val = max(1, round(n * 0.15)) if n >= 3 else 0
    for i, d in enumerate(days):
        day_split[(w, d)] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")

df["split"] = [day_split[(w, d)] for w, d in zip(df["weather"], df["date"])]
df["label"] = df["occupancy"].astype(int)

out = df[["path", "label", "camera", "weather", "date", "dataset", "split"]]
out.to_csv("data/cnr_clean.csv", index=False)

print("\nJumlah hari per cuaca:\n", df.groupby("weather")["date"].nunique())
print("\nJumlah patch per split:\n", out["split"].value_counts())
print("\nSplit x label:\n", pd.crosstab(out["split"], out["label"]))
print("\nSplit x cuaca:\n", pd.crosstab(out["split"], out["weather"]))