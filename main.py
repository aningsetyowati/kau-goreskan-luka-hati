
"""Retrolens - gestur tangan -> efek layar. Mode 1 = LUKA HATI (luka.py), mode 2 = EFEK (efek.py milikmu).

Jalankan:  python main.py            (kamera 0)
Tombol:    1 = mode LUKA   2 = mode EFEK (kalau efek.py ada)   SPASI = paksa hati retak
           b = balik masker badan   m = bisukan suara   l = label tangan   q / Esc = keluar"""
import argparse
import os
import time
import urllib.request

import cv2
import numpy as np

import luka as luka_mod

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODELS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "selfie_segmenter.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
}


def siapkan_model(nama):
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, nama)
    if not os.path.isfile(path):
        print(f"Mengunduh {nama} ...")
        urllib.request.urlretrieve(MODELS[nama], path)
    return path


class Badan:
    """Segmentasi badan (selfie_segmenter) -> alpha float 0..1 (badan = 1).
    Nilai kategori 'badan' ditentukan otomatis: dianggap kelas yang mendominasi tengah-bawah gambar."""

    def __init__(self, vision, mpp, mp):
        opts = vision.ImageSegmenterOptions(
            base_options=mpp.BaseOptions(model_asset_path=siapkan_model("selfie_segmenter.tflite")),
            running_mode=vision.RunningMode.VIDEO, output_category_mask=True)
        self.seg = vision.ImageSegmenter.create_from_options(opts)
        self.mp = mp
        self.badan, self.votes, self.balik = None, [], False

    def alpha(self, rgb_kecil, ts):
        res = self.seg.segment_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb_kecil), ts)
        m = res.category_mask.numpy_view()
        if m.ndim == 3:
            m = m[:, :, 0]
        if self.badan is None:
            h, w = m.shape
            self.votes.append(int(np.median(m[int(h * 0.6):, int(w * 0.3):int(w * 0.7)])))
            if len(self.votes) >= 20:
                self.badan = max(set(self.votes), key=self.votes.count)
            v = self.votes[-1]
        else:
            v = self.badan
        a = (m == v).astype(np.float32)
        return 1 - a if self.balik else a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--lebar", type=int, default=1280)
    ap.add_argument("--tinggi", type=int, default=720)
    ap.add_argument("--tanpa-badan", action="store_true", help="matikan segmentasi (lebih ringan)")
    ap.add_argument("--tanpa-suara", action="store_true")
    ap.add_argument("--tanpa-cermin", action="store_true")
    a = ap.parse_args()

    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=siapkan_model("hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5))
    badan = None if a.tanpa_badan else Badan(vision, mpp, mp)

    suara = {"on": not a.tanpa_suara}
    modes = {"1": luka_mod.Luka(lambda: suara["on"])}
    try:  # mode EFEK milikmu (opsional): taruh efek.py di folder ini
        import efek
        modes["2"] = efek.Efek(lambda: suara["on"], print)
    except Exception as e:
        print("Mode EFEK tidak aktif (efek.py tidak ada / gagal diimpor):", e)
    mode = "2" if "2" in modes else "1"  # efek.py ada -> mulai dari mode EFEK
    modes[mode].enter(time.time())

    cap = cv2.VideoCapture(a.kamera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.lebar)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.tinggi)
    if not cap.isOpened():
        raise SystemExit("Kamera tidak bisa dibuka. Coba --kamera 1")
    t0 = last = time.time()
    last_ts = -1
    cv2.namedWindow("Retrolens - Luka Hati", cv2.WINDOW_NORMAL)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not a.tanpa_cermin:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        now = time.time()
        dt, last = now - last, now
        ts = max(int((now - t0) * 1000), last_ts + 1)
        last_ts = ts
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hand.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        hands = [[(lm.x * w, lm.y * h) for lm in lms] for lms in res.hand_landmarks]
        labels = [hd[0].category_name for hd in res.handedness]
        alpha = None
        if badan is not None:
            kecil = cv2.resize(rgb, (640, int(640 * h / w)))
            alpha = cv2.resize(badan.alpha(kecil, ts), (w, h), interpolation=cv2.INTER_LINEAR)
        m = modes[mode]
        m.update(hands, labels, now, dt, w, h)
        if mode == "1":
            m.draw(frame, now, alpha)
        else:  # efek.py memakai masker uint8: badan = 0, latar = 255
            m.draw(frame, now, None if alpha is None else np.where(alpha > 0.5, 0, 255).astype(np.uint8))
        cv2.imshow("Retrolens - Luka Hati", frame)
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord("q")):
            break
        if chr(k) in modes and chr(k) != mode:
            modes[mode].leave()
            mode = chr(k)
            modes[mode].enter(now)
        elif k == ord(" ") and mode == "1":
            m.paksa_retak(now, w, h)
        elif k == ord("m"):
            suara["on"] = not suara["on"]
        elif k == ord("b") and badan is not None:
            badan.balik = not badan.balik
        elif k == ord("l"):
            luka_mod.LABEL_TANGAN = not luka_mod.LABEL_TANGAN
    for m in modes.values():
        m.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
