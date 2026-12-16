"""Tampilkan semua kamera yang terdeteksi beserta nomornya.

Jalankan: ./retrolens.sh kamera
Lalu pakai: ./retrolens.sh on cam (Mac), ./retrolens.sh on cam 1 (iPhone), atau nomornya, mis: ./retrolens.sh on 2
Tambahkan --list untuk daftar teks saja (tanpa jendela).
"""
import contextlib
import os
import sys
import time

import cv2
import numpy as np

MAX_INDEX = 6
TILE_W, TILE_H = 480, 270


@contextlib.contextmanager
def quiet_stderr():
    # OpenCV mencetak banyak peringatan saat mencoba nomor kamera yang tidak ada.
    saved, devnull = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def grab(index):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION) if sys.platform == "darwin" else cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            return None
        frame, good = None, 0
        deadline = time.time() + 4
        # Ambil beberapa frame: frame pertama kamera macOS sering masih gelap.
        while time.time() < deadline and good < 15:
            ok, f = cap.read()
            if ok and f is not None:
                frame, good = f, good + 1
            else:
                time.sleep(0.05)
        return frame
    finally:
        cap.release()


def camera_names():
    """{nomor: nama} dari OpenCV (kosong kalau versi OpenCV ini tidak bisa membaca nama kamera)."""
    try:
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        return {d.cam_idx: d.cam_name for d in cv2.videoio_registry.enumerateDevices(backend)}
    except (AttributeError, cv2.error):
        return {}


def make_tile(frame, index, name=""):
    h, w = frame.shape[:2]
    scale = min(TILE_W / w, TILE_H / h)
    small = cv2.resize(frame, (int(w * scale), int(h * scale)))
    tile = np.zeros((TILE_H, TILE_W, 3), np.uint8)
    y, x = (TILE_H - small.shape[0]) // 2, (TILE_W - small.shape[1]) // 2
    tile[y:y + small.shape[0], x:x + small.shape[1]] = small
    label = f"KAMERA {index}"
    cv2.putText(tile, label, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
    cv2.putText(tile, label, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
    if name:  # nama kamera (huruf non-ASCII diganti supaya tidak jadi tanda tanya di OpenCV)
        name = name.encode("ascii", "replace").decode()
        cv2.putText(tile, name, (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
        cv2.putText(tile, name, (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return tile


print("Mencari kamera...")
names = camera_names()
found = []
for i in range(MAX_INDEX):
    with quiet_stderr():
        frame = grab(i)
    if frame is not None:
        h, w = frame.shape[:2]
        print(f"  Kamera {i}: {w}x{h}" + (f"  ({names[i]})" if names.get(i) else ""))
        found.append((i, frame))

if not found:
    print("Tidak ada kamera yang terdeteksi.")
    sys.exit(1)

print("Pakai: ./retrolens.sh on cam (kamera Mac) | ./retrolens.sh on cam 1 (iPhone) | atau nomornya, mis: ./retrolens.sh on 2")
if "--list" in sys.argv:
    sys.exit(0)

tiles = [make_tile(f, i, names.get(i, "")) for i, f in found]
cols = min(3, len(tiles))
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])

window = "Daftar Kamera - tekan tombol apa saja untuk menutup"
cv2.imshow(window, grid)
deadline = time.time() + 60
while time.time() < deadline and cv2.waitKey(100) == -1:
    pass
cv2.destroyAllWindows()
cv2.waitKey(1)
