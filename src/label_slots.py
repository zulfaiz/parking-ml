import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

IMG, SLOTS = sys.argv[1], sys.argv[2]
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("data/labels_" + Path(SLOTS).stem.replace("slots_", "") + ".csv")

img = cv2.imread(IMG)
if img is None:
    sys.exit("Gambar tidak ditemukan: " + IMG)
slots = json.loads(Path(SLOTS).read_text())
H, W = img.shape[:2]
SCALE = min(1.0, 1700 / W, 950 / H)
base = cv2.resize(img, None, fx=SCALE, fy=SCALE)
polys = [(np.array(s) * SCALE).astype(np.int32) for s in slots]

labels = [1] * len(slots)                    # 1 = terisi (bawaan), 0 = kosong, -1 = abaikan
if OUT.exists():
    rows = list(csv.DictReader(open(OUT, newline="")))
    if len(rows) == len(slots):
        labels = [int(r["label"]) for r in rows]
    else:
        print("PERINGATAN: jumlah slot berubah, label lama tidak dipakai")
history = []


def warna(l):
    return (0, 0, 255) if l == 1 else ((0, 200, 0) if l == 0 else (150, 150, 150))


def redraw():
    overlay = base.copy()
    for p, l in zip(polys, labels):
        cv2.fillPoly(overlay, [p], warna(l))
    view = cv2.addWeighted(overlay, 0.35, base, 0.65, 0)
    for p, l in zip(polys, labels):
        cv2.polylines(view, [p], True, warna(l), 1)
    cv2.rectangle(view, (0, 0), (view.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(view, "Klik kiri = kosong/terisi | klik kanan = abaikan/terisi | u=undo s=simpan q=keluar",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(view, f"terisi {labels.count(1)} | kosong {labels.count(0)} | abaikan {labels.count(-1)} | total {len(labels)}",
                (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.imshow("label slot", view)


def on_mouse(event, x, y, flags, param):
    if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
        return
    for i, p in enumerate(polys):
        if cv2.pointPolygonTest(p.astype(np.float32).reshape(-1, 1, 2), (float(x), float(y)), False) >= 0:
            history.append((i, labels[i]))
            if event == cv2.EVENT_LBUTTONDOWN:
                labels[i] = 0 if labels[i] == 1 else 1
            else:
                labels[i] = 1 if labels[i] == -1 else -1
            break
    redraw()


def simpan():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"])
        for i, (s, l) in enumerate(zip(slots, labels)):
            w.writerow([i, l] + [v for pt in s for v in pt])
    print(f"Tersimpan: {OUT} | terisi {labels.count(1)}, kosong {labels.count(0)}, abaikan {labels.count(-1)}")


cv2.namedWindow("label slot")
cv2.setMouseCallback("label slot", on_mouse)
redraw()
while True:
    k = cv2.waitKey(50) & 0xFF
    if k == ord("u") and history:
        i, l = history.pop()
        labels[i] = l
        redraw()
    elif k == ord("s"):
        simpan()
    elif k == ord("q"):
        simpan()
        break
cv2.destroyAllWindows()