"""Retrolens - perekam gestur & laporan kepekaan.

Di aplikasi: tekan k = mulai/berhenti merekam titik-titik tangan ke hasil/gestur_*.jsonl (tanpa video).
Sambil merekam, lakukan gerakan yang biasa kamu pakai: mencubit, mengepal, menghentak, memukul ke depan, dll.

Analisis (tanpa kamera):  venv/bin/python gestur.py hasil/gestur_XXXX.jsonl
Hasilnya laporan kepekaan: angka yang disarankan untuk pengaturan di bagian atas ketapel.py, menara.py,
kekuatan.py, tinju.py, dibandingkan dengan nilai sekarang. Laporan juga disimpan sebagai .txt di sebelah rekaman."""
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class Recorder:
    def __init__(self, folder=None):
        self.folder = folder or os.path.join(HERE, "hasil")
        self.f = None
        self.path = None
        self.t0 = 0.0
        self.frames = 0

    @property
    def on(self):
        return self.f is not None

    def toggle(self, now):
        """Mulai / berhenti. Kembalikan pesan untuk ditampilkan."""
        if self.f is None:
            os.makedirs(self.folder, exist_ok=True)
            self.path = os.path.join(self.folder, time.strftime("gestur_%Y%m%d_%H%M%S.jsonl"))
            self.f = open(self.path, "w")
            self.t0, self.frames = now, 0
            return "REKAM GESTUR: mulai (k lagi = berhenti)"
        self.stop()
        return f"Gestur tersimpan: hasil/{os.path.basename(self.path)} ({self.frames} frame)"

    def add(self, now, mode, hands, labels, w, h):
        if self.f is None:
            return
        rec = {"t": round(now - self.t0, 4), "mode": mode, "w": w, "h": h, "labels": list(labels),
               "hands": [[[round(x / w, 5), round(y / h, 5)] for x, y in p] for p in hands]}
        self.f.write(json.dumps(rec) + "\n")
        self.frames += 1

    def stop(self):
        if self.f is not None:
            self.f.close()
            self.f = None

    def draw(self, img, now, s):
        if self.f is None:
            return
        secs = int(now - self.t0)
        h, w = img.shape[:2]
        x, y = int(w - 250 * s), int(128 * s)  # kanan atas, di bawah FPS / REC
        if int(now * 2) % 2:
            cv2.circle(img, (x, y - int(6 * s)), int(8 * s), (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(img, f"REKAM GESTUR {secs // 60:02d}:{secs % 60:02d}", (x + int(16 * s), y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (0, 0, 255), 2, cv2.LINE_AA)


# ---------------------------------------------------------------------
# Analisis
# ---------------------------------------------------------------------

def load(path):
    frames = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                r["hands"] = [[(x * r["w"], y * r["h"]) for x, y in p] for p in r["hands"]]
                frames.append(r)
    return frames


def _two_groups(v):
    """Bagi nilai 1D jadi dua kelompok (k-means sederhana). Kembalikan (rendah, tinggi) atau None."""
    v = np.sort(np.asarray(v, float))
    if len(v) < 20:
        return None
    a, b = np.percentile(v, 15), np.percentile(v, 85)
    for _ in range(30):
        mid = (a + b) / 2
        lo, hi = v[v < mid], v[v >= mid]
        if not len(lo) or not len(hi):
            return None
        a, b = lo.mean(), hi.mean()
    return lo, hi


def _tracks(frames):
    """Pisahkan per tangan (label kiri/kanan, kalau kosong urutan) -> daftar (t, titik)."""
    tr = {}
    for r in frames:
        labs = r["labels"] if len(set(r["labels"])) == len(r["labels"]) and all(r["labels"]) else \
            [str(i) for i in range(len(r["hands"]))]
        for lab, p in zip(labs, r["hands"]):
            tr.setdefault(lab, []).append((r["t"], p))
    return tr


def analyze(frames, current=None):
    """Kembalikan baris-baris laporan (bahasa Indonesia)."""
    cur = current or {}
    out = []
    if len(frames) < 30:
        return ["Rekaman terlalu pendek (kurang dari 30 frame). Rekam minimal 20-30 detik."]
    dur = frames[-1]["t"] - frames[0]["t"]
    seen = sum(1 for r in frames if r["hands"])
    out.append(f"Rekaman {dur:.1f} detik, {len(frames)} frame (~{len(frames) / max(dur, 1e-3):.0f} fps). "
               f"Tangan terlihat di {100 * seen / len(frames):.0f}% frame.")
    pinch, reach, sizes, speeds, grows = [], [], [], [], []
    for lab, seq in _tracks(frames).items():
        for i, (t, p) in enumerate(seq):
            s = max(1.0, _dist(p[0], p[9]))
            sizes.append(s / frames[0]["h"])
            pinch.append(_dist(p[4], p[8]) / s)
            reach.append(max(_dist(p[k], p[0]) for k in (8, 12, 16, 20)) / s)
            j = i
            while j > 0 and t - seq[j - 1][0] <= 0.15:
                j -= 1
            if j < i and t - seq[j][0] > 0.05:
                t0, q = seq[j]
                palm = lambda pp: (sum(pp[k][0] for k in (0, 5, 9, 13, 17)) / 5, sum(pp[k][1] for k in (0, 5, 9, 13, 17)) / 5)
                speeds.append(_dist(palm(p), palm(q)) / (t - t0) / s)
                grows.append(s / max(1.0, _dist(q[0], q[9])))
    if not pinch:
        return out + ["Tidak ada tangan yang terlihat di rekaman."]
    sz = np.array(sizes)
    out.append(f"Ukuran tangan (pergelangan-pangkal jari tengah / tinggi layar): median {np.median(sz):.2f}, "
               f"rentang {np.percentile(sz, 5):.2f}-{np.percentile(sz, 95):.2f}.")
    if np.median(sz) < 0.08:
        out.append("  -> Tangan cukup jauh/kecil di kamera; deteksi gestur halus (cubit) bisa kurang stabil. Coba lebih dekat.")

    out.append("")
    out.append("CUBIT (jarak jempol-telunjuk / ukuran tangan):")
    g = _two_groups(pinch)
    if g is None or g[0].mean() > 0.3 or g[1].mean() - g[0].mean() < 0.25:
        out.append("  Tidak terlihat cubitan yang jelas. Rekam ulang sambil mencubit-buka berulang kali.")
    else:
        lo, hi = g
        close = float(np.clip(np.percentile(lo, 90) + 0.05, 0.15, 0.5))
        opn = float(np.clip(max(close + 0.12, np.percentile(hi, 10) - 0.05), close + 0.08, 0.9))
        out.append(f"  saat mencubit: median {np.median(lo):.2f} (90% di bawah {np.percentile(lo, 90):.2f}); "
                   f"saat terbuka: median {np.median(hi):.2f} (10% di bawah {np.percentile(hi, 10):.2f})")
        out.append(f"  SARAN  CUBIT_TUTUP = {close:.2f} (sekarang {cur.get('CUBIT_TUTUP', '?')}),  "
                   f"CUBIT_BUKA = {opn:.2f} (sekarang {cur.get('CUBIT_BUKA', '?')})  -> ketapel.py & menara.py")

    out.append("")
    out.append("KEPAL (ujung jari terjauh dari pergelangan / ukuran tangan):")
    g = _two_groups(reach)
    if g is None or g[1].mean() - g[0].mean() < 0.4:
        out.append("  Tidak terlihat kepalan & tangan terbuka yang jelas. Rekam sambil mengepal-membuka.")
    else:
        lo, hi = g
        thr = float((np.percentile(lo, 90) + np.percentile(hi, 10)) / 2)
        out.append(f"  kepal: median {np.median(lo):.2f}; terbuka: median {np.median(hi):.2f}")
        out.append(f"  SARAN  batas kepal = {thr:.2f} (sekarang 1.25 di kekuatan.py hand_info: fist=max(r) < 1.25)")

    sp = np.array(speeds)
    if len(sp) > 20:
        p95, p99 = np.percentile(sp, 95), np.percentile(sp, 99)
        peaks = sp[sp > p95]
        sug = float(max(p95 * 1.2, np.median(peaks) * 0.75))
        out.append("")
        out.append("HENTAKAN / LEMPAR (kecepatan telapak, ukuran tangan per detik):")
        out.append(f"  gerak biasa (95%) di bawah {p95:.1f}; hentakan tercepat (99%) {p99:.1f}, maks {sp.max():.1f}")
        out.append(f"  SARAN  LEMPAR_KECEPATAN = {sug:.1f} (sekarang {cur.get('LEMPAR_KECEPATAN', '?')}) -> kekuatan.py;  "
                   f"PUKUL_CEPAT = {sug * 0.7:.1f} (sekarang {cur.get('PUKUL_CEPAT', '?')}) -> tinju.py")
    gr = np.array(grows)
    if len(gr) > 20:
        p95, p99 = np.percentile(gr, 95), np.percentile(gr, 99)
        sug = float(np.clip((p95 + p99) / 2, 1.08, 1.5))
        out.append("")
        out.append("PUKUL KE DEPAN (tangan membesar dalam 0,15 detik):")
        out.append(f"  95% di bawah x{p95:.2f}; pukulan terkuat (99%) x{p99:.2f}")
        out.append(f"  SARAN  PUKUL_MEMBESAR = {sug:.2f} (sekarang {cur.get('PUKUL_MEMBESAR', '?')}) -> tinju.py")
    return out


def current_settings():
    cur = {}
    sys.path.insert(0, HERE)
    try:
        import ketapel
        cur["CUBIT_TUTUP"], cur["CUBIT_BUKA"] = ketapel.CUBIT_TUTUP, ketapel.CUBIT_BUKA
    except Exception:
        pass
    try:
        import kekuatan
        cur["LEMPAR_KECEPATAN"] = kekuatan.LEMPAR_KECEPATAN
    except Exception:
        pass
    try:
        import tinju
        cur["PUKUL_CEPAT"], cur["PUKUL_MEMBESAR"] = tinju.PUKUL_CEPAT, tinju.PUKUL_MEMBESAR
    except Exception:
        pass
    return cur


def main(argv):
    if len(argv) < 2:
        folder = os.path.join(HERE, "hasil")
        files = sorted(f for f in os.listdir(folder) if f.startswith("gestur_")) if os.path.isdir(folder) else []
        if not files:
            print("Belum ada rekaman. Di aplikasi tekan k untuk merekam gestur, lalu jalankan:")
            print("  venv/bin/python gestur.py hasil/gestur_XXXX.jsonl")
            return 1
        path = os.path.join(folder, files[-1])
        print(f"(memakai rekaman terbaru: {files[-1]})")
    else:
        path = argv[1]
    lines = ["LAPORAN KEPEKAAN GESTUR - " + os.path.basename(path), ""] + analyze(load(path), current_settings())
    text = "\n".join(lines)
    print(text)
    with open(os.path.splitext(path)[0] + "_laporan.txt", "w") as f:
        f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
