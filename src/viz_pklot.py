from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path("data/PKLot/test")
df = pd.read_csv("outputs/pklot_predictions_unstretch1.csv")


def crop(r):
    img = Image.open(ROOT / r.file).convert("RGB").resize((1280, 720))
    sx, sy = 2.0, 1.125
    box = (max(0, r.x * sx), max(0, r.y * sy),
           min(img.width, (r.x + r.w) * sx), min(img.height, (r.y + r.h) * sy))
    return img.crop(tuple(int(v) for v in box))


def grid(sub, judul, nama):
    s = sub.sample(min(16, len(sub)), random_state=1)
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for ax, (_, r) in zip(axes.ravel(), s.iterrows()):
        ax.imshow(crop(r)); ax.axis("off")
        ax.set_title(f"{r.file[:10]} jam {r.jam} conf {r.conf:.2f}", fontsize=8)
    for ax in axes.ravel()[len(s):]:
        ax.axis("off")
    fig.suptitle(judul); fig.tight_layout()
    fig.savefig(f"outputs/{nama}.png", dpi=130); plt.close(fig)


grid(df[(df.label == 0) & (df.pred == 1)], "ASLI empty, prediksi occupied (SALAH)", "pklot_empty_salah")
grid(df[(df.label == 0) & (df.pred == 0)], "ASLI empty, prediksi empty (benar)", "pklot_empty_benar")
print("Tersimpan: outputs/pklot_empty_salah.png dan outputs/pklot_empty_benar.png")