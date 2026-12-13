import sys
from pathlib import Path

import cv2
import numpy as np

sift = cv2.SIFT_create(4000)


def feats(p):
    g = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
    return sift.detectAndCompute(cv2.resize(g, (1920, 1080)), None)


for name in sys.argv[1:]:
    d = Path("data/footage_check") / name
    k0, d0 = feats(d / "frame_1.jpg")
    print(name)
    for i in range(2, 7):
        k1, d1 = feats(d / f"frame_{i}.jpg")
        pairs = [m for m in cv2.BFMatcher().knnMatch(d1, d0, k=2) if len(m) == 2]
        good = [a for a, b in pairs if a.distance < 0.7 * b.distance]
        if len(good) < 10:
            print(f"  frame {i}: titik cocok terlalu sedikit ({len(good)})")
            continue
        src = np.float32([k1[g.queryIdx].pt for g in good])
        dst = np.float32([k0[g.trainIdx].pt for g in good])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
        c = np.array([960, 540, 1.0])                      # pergeseran di tengah gambar
        dx, dy = (M @ c - c[:2]) * 2                       # x2 = kembali ke ukuran 4K
        skala = float(np.hypot(M[0, 0], M[1, 0]))
        putar = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        print(f"  frame {i} vs 1: geser x {dx:+.1f} px, y {dy:+.1f} px | skala {skala:.4f} | "
              f"putar {putar:+.2f} derajat | titik cocok {int(inl.sum())}")