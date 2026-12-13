import json
import sys
from pathlib import Path

import cv2
import numpy as np

IMG = sys.argv[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/slots_" + Path(IMG).stem + ".json")
BLOCKS = OUT.with_suffix(".blocks.json")

img = cv2.imread(IMG)
if img is None:
    sys.exit("Gambar tidak ditemukan: " + IMG)
H, W = img.shape[:2]
SCALE = min(1.0, 1700 / W, 950 / H)
HINT = ["awal deretan, tepi A", "akhir deretan, tepi A",
        "akhir deretan, tepi seberang", "awal deretan, tepi seberang"]

blocks = json.loads(BLOCKS.read_text()) if BLOCKS.exists() else []
clicks = []
typing = None            # None = sedang klik sudut; string = sedang mengetik jumlah slot


def make_slots(c, n, m=1):
    pA, pB, pC, pD = [np.array(p, dtype=np.float64) for p in c]

    def P(t, u):
        return (1 - u) * (pA + (pB - pA) * t) + u * (pD + (pC - pD) * t)

    out = []
    for k in range(n):
        for j in range(m):
            t0, t1, u0, u1 = k / n, (k + 1) / n, j / m, (j + 1) / m
            out.append([P(t0, u0), P(t1, u0), P(t1, u1), P(t0, u1)])
    return out


def parse(t):
    n, _, m = t.partition("x")
    return (int(n) if n else 0), (int(m) if m else 1)


def all_slots():
    res = []
    for b in blocks:
        res += make_slots(b["corners"], b["n"], b.get("m", 1))
    return res


def redraw():
    view = cv2.resize(img, None, fx=SCALE, fy=SCALE)
    for s in all_slots():
        cv2.polylines(view, [(np.array(s) * SCALE).astype(np.int32)], True, (0, 255, 0), 1)
    if len(clicks) == 4:
        n, m = parse(typing or "")
        for s in make_slots(clicks, max(1, n), max(1, m)):
            cv2.polylines(view, [(np.array(s) * SCALE).astype(np.int32)], True, (255, 255, 0), 1)
    for p in clicks:
        cv2.circle(view, (int(p[0] * SCALE), int(p[1] * SCALE)), 4, (0, 0, 255), -1)
    if typing is not None:
        teks = f"Ketik deretan atau deretanXkolom, mis. 20x2 : {typing}_   (Enter = ok, Esc = batal)"
    else:
        teks = f"Klik sudut {len(clicks) + 1}/4: {HINT[len(clicks)]}"
    cv2.rectangle(view, (0, 0), (view.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(view, teks, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(view, f"blok: {len(blocks)} | slot: {len(all_slots())} | u=undo  s=simpan  q=keluar",
                (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.imshow("tandai blok", view)


def on_mouse(event, x, y, flags, param):
    global typing
    if event == cv2.EVENT_RBUTTONDOWN and typing is None and not clicks:
        for i in range(len(blocks) - 1, -1, -1):
            quad = (np.array(blocks[i]["corners"], dtype=np.float32) * SCALE).reshape(-1, 1, 2)
            if cv2.pointPolygonTest(quad, (float(x), float(y)), False) >= 0:
                blocks.pop(i)
                break
        redraw()
    elif event == cv2.EVENT_LBUTTONDOWN and typing is None and len(clicks) < 4:
        clicks.append([x / SCALE, y / SCALE])
        if len(clicks) == 4:
            typing = ""
        redraw()


def simpan():
    slots = [[[round(float(x), 1), round(float(y), 1)] for x, y in s] for s in all_slots()]
    OUT.write_text(json.dumps(slots))
    BLOCKS.write_text(json.dumps(blocks))
    print("Tersimpan:", len(blocks), "blok,", len(slots), "slot ->", OUT)


cv2.namedWindow("tandai blok")
cv2.setMouseCallback("tandai blok", on_mouse)
redraw()
while True:
    k = cv2.waitKey(50) & 0xFF
    if k == 255:
        continue
    if typing is not None:
        if 48 <= k <= 57:
            typing += chr(k)
        elif k in (ord("x"), ord("X")) and "x" not in typing:
            typing += "x"
        elif k == 8:
            typing = typing[:-1]
        elif k == 13 and parse(typing)[0] > 0:
            n, m = parse(typing)
            blocks.append({"corners": [list(p) for p in clicks], "n": n, "m": max(1, m)})
            clicks.clear()
            typing = None
        elif k == 27:
            clicks.clear()
            typing = None
    elif k == ord("u"):
        if clicks:
            clicks.pop()
        elif blocks:
            blocks.pop()
    elif k == 27:
        clicks.clear()
    elif k == ord("s"):
        simpan()
    elif k == ord("q"):
        simpan()
        break
    redraw()
cv2.destroyAllWindows()