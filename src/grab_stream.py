import sys
import time
from pathlib import Path

import cv2
import yt_dlp

URL = sys.argv[1] if len(sys.argv) > 1 else input("https://www.youtube.com/watch?v=EPKWu223XEg").strip()
JUMLAH = 3          # banyak gambar yang disimpan
JEDA = 5           # detik antar gambar
OUT = Path("data/stream_kosong")
OUT.mkdir(parents=True, exist_ok=True)

# Alamat stream asli berubah-ubah dan kedaluwarsa, jadi selalu diambil ulang dari link YouTube
with yt_dlp.YoutubeDL({"quiet": True, "format": "best[height<=1080]/best"}) as ydl:
    info = ydl.extract_info(URL, download=False)
print("Judul:", info.get("title"))
print("Channel:", info.get("uploader"))
print("Live:", info.get("is_live"))
print("Resolusi:", info.get("width"), "x", info.get("height"))

cap = cv2.VideoCapture(info["url"])
if not cap.isOpened():
    sys.exit("Gagal membuka stream. Kirim pesan error ini ke Claude.")

n = 0
while n < JUMLAH:
    ok, frame = cap.read()
    if not ok:
        sys.exit("Gagal membaca frame.")
    n += 1
    p = OUT / f"frame_{n}.jpg"
    cv2.imwrite(str(p), frame)
    print("Tersimpan:", p, frame.shape[:2])
    t0 = time.time()
    while time.time() - t0 < JEDA:      # kosongkan buffer sambil menunggu
        cap.grab()
cap.release()