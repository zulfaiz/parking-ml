import sys
from pathlib import Path

import cv2

VIDEO = sys.argv[1]
OUT = Path("data/footage_check") / Path(VIDEO).stem
OUT.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    sys.exit("Video tidak bisa dibuka: " + VIDEO)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Resolusi {w}x{h} | fps {fps:.1f} | frame {n} | durasi {n / fps / 60:.1f} menit")

for k in range(6):                      # 6 frame tersebar merata di seluruh video
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (k + 0.5) / 6))
    ok, frame = cap.read()
    if ok:
        p = OUT / f"frame_{k + 1}.jpg"
        cv2.imwrite(str(p), frame)
        print("tersimpan", p)
cap.release()