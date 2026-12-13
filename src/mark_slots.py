import json
import sys
from pathlib import Path

import cv2
import numpy as np

IMG = sys.argv[1] if len(sys.argv) > 1 else "data/stream_test/frame_1.jpg"
OUT = Path("data/slots_collingwood.json")
SCALE = 0.6      # tampilan diperkecil agar muat di layar; koordinat disimpan di ukuran asli

img = cv2.imread(IMG)   
if img is None:
    sys.exit("Gambar tidak ditemukan: " + IMG)
img = cv2.resize(img, (1920, 1080))

slots = json.loads(OUT.read_text()) if OUT.exists() else []
current = []


def redraw():
    view = cv2.resize(img, None, fx=SCALE, fy=SCALE)
    for i, s in enumerate(slots, 1):
        pts = (np.array(s) * SCALE).astype(np.int32)
        cv2.polylines(view, [pts], True, (0, 255, 0), 1)
        cx, cy = pts.mean(axis=0).astype(int)
        cv2.putText(view, str(i), (cx - 6, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for p in current:
        cv2.circle(view, (int(p[0] * SCALE), int(p[1] * SCALE)), 3, (0, 0, 255), -1)
    cv2.putText(view, f"slot: {len(slots)} | titik: {len(current)}/4 | u=undo s=simpan q=keluar",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.imshow("tandai slot", view)


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        current.append([x / SCALE, y / SCALE])
        if len(current) == 4:
            slots.append([[round(a, 1), round(b, 1)] for a, b in current])
            current.clear()
        redraw()


def simpan():
    OUT.write_text(json.dumps(slots))
    print("Tersimpan:", len(slots), "slot ->", OUT)


cv2.namedWindow("tandai slot")
cv2.setMouseCallback("tandai slot", on_mouse)
redraw()
while True:
    k = cv2.waitKey(50) & 0xFF
    if k == ord("u"):
        if current:
            current.pop()
        elif slots:
            slots.pop()
        redraw()
    elif k == ord("s"):
        simpan()
    elif k == ord("q"):
        simpan()
        break
cv2.destroyAllWindows()