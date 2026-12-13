import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import yt_dlp

URL = sys.argv[1] if len(sys.argv) > 1 else "https://www.youtube.com/watch?v=EPKWu223XEg"
EVERY = 120                      # detik antar frame
OUT = Path("data/collected")
OUT.mkdir(parents=True, exist_ok=True)


def open_cap():
    with yt_dlp.YoutubeDL({"quiet": True, "format": "best[height<=1080]/best"}) as ydl:
        info = ydl.extract_info(URL, download=False)
    return cv2.VideoCapture(info["url"])


cap, last = None, 0.0
while True:
    try:
        if cap is None or not cap.isOpened():
            cap = open_cap()
        if not cap.grab():                       # stream putus: sambung ulang
            cap.release()
            cap = None
            time.sleep(5)
            continue
        if time.time() - last >= EVERY:
            ok, frame = cap.retrieve()
            if ok:
                last = time.time()
                p = OUT / f"{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                print("tersimpan", p.name, flush=True)
    except KeyboardInterrupt:
        break
    except Exception as e:
        print("error:", e, "- coba lagi 30 detik", flush=True)
        cap = None
        time.sleep(30)