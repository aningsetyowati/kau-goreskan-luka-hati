"""Retrolens - mode EFEK: gestur tangan memicu efek layar penuh, sebagian tampil di BELAKANG badanmu.

JEMPOL BAWAH  = badai: hujan deras + petir menyambar        (2 tangan = BADAI MAX, petir bisa menyambar tangan)
LOVE (jari)   = hati-hati lucu keluar dari jarimu            (hati DUA tangan = HUJAN CINTA MAX)
METAL         = disko: bola disko, laser, asap, musik         (2 tangan = DISKO MAX + strobo + laser dari jari)
TELUNJUK ATAS = petir keluar dari ujung telunjuk              (2 tangan = busur listrik di antara kedua tangan)
DUA TELAPAK   = aura api di sekeliling badan; tahan terus sampai MAX (api biru)

Semua efek cahaya dihitung di resolusi kecil (LEBAR_KERJA) lalu diperbesar, supaya tetap lancar di kamera 1080p.
Suara & musik dibuat langsung dengan numpy (tanpa file audio) dan diputar lewat sounddevice."""
import math
import os
import threading
from types import SimpleNamespace

import cv2
import numpy as np

import jari

# ===================== PENGATURAN =====================
LABEL_TANGAN = True       # kerangka tangan + tulisan "Kiri: 3 jari | Metal" dan nama jari yang tegak
DI_BELAKANG_BADAN = True  # efek latar (laser, hujan, petir langit, aura) di belakang badan (butuh selfie_segmenter)
TAHAN = 0.25              # detik gestur harus ditahan sebelum efek menyala
LEPAS = 0.6               # detik efek tetap menyala setelah gestur hilang (supaya tidak berkedip)
AURA_MAX = 2.5            # detik dua telapak ditahan sampai aura menjadi MAX
JUMLAH_HUJAN = 900        # butir hujan (MAX = 2x). Kurangi kalau terasa berat
MAKS_HATI = 90            # jumlah hati maksimal di layar
LEBAR_KERJA = 720         # lebar lapisan cahaya. Kecilkan (mis. 560) kalau berat, besarkan (mis. 960) supaya lebih tajam
GUNCANG = True            # layar berguncang saat petir besar / MAX
VOLUME = 0.8              # volume suara & musik mode ini (0 - 1)
BPM = 124                 # tempo musik disko
BADAN = 0                 # nilai masker segmentasi untuk badan (selfie_segmenter: badan = 0, latar = 255)
# ======================================================

SR = 44100
NAMA_EFEK = ("badai", "cinta", "disko", "listrik", "aura")
NAMA_JARI = ["Jempol", "Telunjuk", "Tengah", "Manis", "Kelingking"]
NAMA_GESTUR = {"turun": "Jempol bawah", "love": "Love", "metal": "Metal", "tunjuk": "Telunjuk atas",
               "telapak": "Telapak", "hati": "Love 2 tangan"}
GESTUR_EFEK = {"turun": "badai", "love": "cinta", "metal": "disko", "tunjuk": "listrik"}
# (judul, warna glow BGR)
JUDUL = {"badai": ("BADAI PETIR", (255, 190, 120)), "cinta": ("HUJAN CINTA", (190, 110, 255)),
         "disko": ("DISKO LASER", (255, 80, 255)), "listrik": ("PETIR JARI", (255, 220, 120)),
         "aura": ("AURA API", (30, 140, 255))}
SUARA_MULAI = {"badai": "kilat", "cinta": "chime", "disko": "zwoop", "listrik": "zap", "aura": "whoosh"}
# Warna & suasana tiap efek: (pengali warna BGR, gelap atas, vinyet, pudar warna)
SUASANA = {"badai": ((0.52, 0.44, 0.38), 0.55, 0.5, 0.55), "cinta": ((0.92, 0.82, 1.0), 0.0, 0.3, 0.0),
           "disko": ((0.42, 0.33, 0.40), 0.3, 0.55, 0.25), "listrik": ((0.5, 0.42, 0.36), 0.35, 0.5, 0.5),
           "aura": ((0.5, 0.58, 0.72), 0.25, 0.45, 0.35)}
PALET = [(60, 255, 60), (255, 60, 255), (255, 255, 40), (60, 60, 255), (255, 110, 40), (40, 230, 255)]
HATI_WARNA = [(150, 80, 255), (80, 60, 245), (205, 170, 255), (210, 80, 235), (120, 130, 255)]
FONT_TEBAL = ["/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]
FONT_JUDUL = ["/System/Library/Fonts/Supplemental/Arial Black.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]


# ---------------------------------------------------------------------
# Gestur
# ---------------------------------------------------------------------

def d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hsize(p):
    return max(1.0, d(p[0], p[9]))


def palm(p):
    return (sum(p[i][0] for i in (0, 5, 9, 13, 17)) / 5, sum(p[i][1] for i in (0, 5, 9, 13, 17)) / 5)


def classify(p, up):
    """Gestur satu tangan: 'turun', 'love', 'metal', 'tunjuk', 'telapak', atau None. up = jari.fingers_up(p)."""
    s = hsize(p)
    fold = [not u for u in up[1:]]  # telunjuk..kelingking terlipat
    # Jempol ke bawah: jari lain terkepal, jempol menunjuk hampir tegak ke bawah dan ujungnya di bawah
    # pergelangan. (Tangan yang sedang membentuk hati dua tangan: jempolnya miring & tidak di bawah pergelangan.)
    tx, ty = p[4][0] - p[2][0], p[4][1] - p[2][1]
    if (sum(fold) >= 3 and d(p[4], p[5]) > 0.7 * s and p[4][1] > p[5][1] + 0.45 * s and p[4][1] > p[3][1]
            and ty > 0.75 * math.hypot(tx, ty) and p[4][1] > p[0][1] + 0.25 * s):
        return "turun"
    # Love jari (finger heart): jempol menyilang ujung telunjuk, jari lain terlipat. Bedanya dengan kepalan:
    # ujung telunjuk & jempol tidak masuk ke telapak.
    if (fold[1] and fold[2] and fold[3] and min(d(p[4], p[8]), d(p[4], p[7])) < 0.4 * s
            and d(p[8], p[0]) > 1.1 * s and d(p[4], p[0]) > 1.1 * s):
        return "love"
    if up[1] and up[4] and not up[2] and not up[3]:
        return "metal"
    if up[1] and not up[2] and not up[3] and not up[4]:
        vx, vy = p[8][0] - p[5][0], p[8][1] - p[5][1]
        if vy < -0.6 * math.hypot(vx, vy):
            return "tunjuk"
    if all(up):
        return "telapak"
    return None


def two_hand_heart(a, b, ua, ub):
    """Hati dua tangan: kedua jempol bertemu di bawah, telunjuk/jari tengah bertemu di atas. -> (pusat, ukuran)."""
    s = (hsize(a) + hsize(b)) / 2
    if sum(ua[1:]) >= 4 and sum(ub[1:]) >= 4:
        return None  # dua telapak terbuka yang menempel, bukan hati
    if d(a[4], b[4]) > 0.7 * s:
        return None
    top = min(((a[i], b[i]) for i in (8, 12)), key=lambda q: d(*q))
    if d(*top) > 0.75 * s:
        return None
    ty, by = (top[0][1] + top[1][1]) / 2, (a[4][1] + b[4][1]) / 2
    if ty > by - 0.5 * s:
        return None  # ujung atas harus di atas jempol
    cx = (top[0][0] + top[1][0] + a[4][0] + b[4][0]) / 4
    return (cx, (ty + by) / 2), max(by - ty, 0.8 * s)


# ---------------------------------------------------------------------
# Alat gambar
# ---------------------------------------------------------------------

def C(color, k):
    return (float(color[0]) * k, float(color[1]) * k, float(color[2]) * k)


def fbm(rng, h, w, octaves=4, base=4):
    """Noise halus (fractal) yang bisa disambung di tepi (untuk digulir terus)."""
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        g = rng.random((n, n)).astype(np.float32)
        big = cv2.resize(np.tile(g, (3, 3)), (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)
        out += big[h:2 * h, w:2 * w] * amp
        tot += amp
        amp *= 0.5
    out -= out.min()
    return out / max(1e-6, out.max())


def bolt_path(rng, a, b, rough=0.22, depth=5):
    """Garis petir zig-zag dari a ke b (titik tengah digeser acak berulang kali)."""
    pts = np.array([a, b], np.float32)
    for _ in range(depth):
        p, q = pts[:-1], pts[1:]
        dv = q - p
        L = np.hypot(dv[:, 0], dv[:, 1])[:, None]
        nrm = np.stack([-dv[:, 1], dv[:, 0]], 1) / np.maximum(L, 1e-6)
        m = (p + q) / 2 + nrm * rng.normal(0, 1, (len(p), 1)).astype(np.float32) * L * rough * 0.5
        out = np.empty((len(pts) + len(m), 2), np.float32)
        out[0::2], out[1::2] = pts, m
        pts = out
    return pts


def make_bolt(rng, a, b, rough=0.22, depth=5, branches=3):
    """Petir bercabang: [(titik, tebal relatif)]."""
    main = bolt_path(rng, a, b, rough, depth)
    out = [(main, 1.0)]
    L = d(a, b)
    for _ in range(branches):
        i = int(rng.integers(len(main) // 6, max(len(main) // 6 + 1, len(main) * 3 // 4)))
        p = main[i]
        dv = main[min(i + 3, len(main) - 1)] - p
        ang = math.atan2(dv[1], dv[0]) + rng.choice([-1, 1]) * rng.uniform(0.3, 0.9)
        ln = L * rng.uniform(0.12, 0.35)
        q = (p[0] + ln * math.cos(ang), p[1] + ln * math.sin(ang))
        out.append((bolt_path(rng, p, q, rough * 1.1, max(2, depth - 1)), 0.5))
    return out


def draw_bolts(layer, bolts, k, glow, core, inten, gw, cw):
    for pts, ws in bolts:
        P = (pts * k).astype(np.int32)
        cv2.polylines(layer, [P], False, C(glow, inten * (0.6 + 0.4 * ws)), max(1, int(gw * ws)), cv2.LINE_AA)
    for pts, ws in bolts:
        P = (pts * k).astype(np.int32)
        cv2.polylines(layer, [P], False, C(core, inten), max(1, int(cw * ws)), cv2.LINE_AA)


def to_sprite(P, A):
    """Sprite float (warna premultiplied, alpha 0..1) -> uint8 siap tempel: (warna premultiplied, 255 - alpha 3 kanal)."""
    P8 = np.clip(P, 0, 255).astype(np.uint8)
    I8 = cv2.cvtColor(np.clip(255 - A * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return P8, I8


def blit(img, P8, I8, x, y, op=1.0):
    """Tempel sprite uint8 (lihat to_sprite) dengan pojok kiri atas di (x, y): img = img * (1 - alpha) + warna."""
    h, w = img.shape[:2]
    sh, sw = I8.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + sw), min(h, y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    sp = P8[y0 - y:y1 - y, x0 - x:x1 - x]
    si = I8[y0 - y:y1 - y, x0 - x:x1 - x]
    if op < 0.999:
        sp = cv2.convertScaleAbs(sp, alpha=op)
        si = cv2.convertScaleAbs(si, alpha=op, beta=255 * (1 - op))
    roi = img[y0:y1, x0:x1]
    cv2.multiply(roi, si, dst=roi, scale=1 / 255)
    cv2.add(roi, sp, dst=roi)


def make_heart(S, color, face):
    """Sprite hati mengkilap (warna premultiplied, alpha), opsional dengan wajah lucu."""
    N = S * 4  # digambar 4x lebih besar lalu diperkecil supaya tepinya halus
    t = np.linspace(0, 2 * np.pi, 400)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    sc = 0.86 * N / max(np.ptp(x), np.ptp(y))
    pts = np.stack([(x - (x.max() + x.min()) / 2) * sc + N / 2, (y - (y.max() + y.min()) / 2) * sc + N / 2], 1)
    m = np.zeros((N, N), np.uint8)
    cv2.fillPoly(m, [pts.astype(np.int32)], 255, cv2.LINE_AA)
    A = cv2.resize(m, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    dome = cv2.GaussianBlur(A, (0, 0), S * 0.1)
    yy = np.linspace(0, 1, S, dtype=np.float32)[:, None]
    shade = (0.45 + 0.75 * dome) * (1.1 - 0.3 * yy)
    rgb = np.array(color, np.float32)[None, None, :] * shade[:, :, None]
    edge = A - cv2.erode(A, np.ones((3, 3), np.uint8), iterations=max(1, S // 50))
    rgb *= (1 - 0.45 * edge)[:, :, None]
    hl = np.zeros((S, S), np.float32)
    cv2.ellipse(hl, (int(0.31 * S), int(0.3 * S)), (int(0.11 * S), int(0.06 * S)), -35, 0, 360, 1.0, -1, cv2.LINE_AA)
    cv2.circle(hl, (int(0.43 * S), int(0.23 * S)), max(1, int(0.025 * S)), 1.0, -1, cv2.LINE_AA)
    hl = cv2.GaussianBlur(hl, (0, 0), max(0.6, S * 0.015)) * 0.85
    rgb = rgb * (1 - hl[:, :, None]) + 255 * hl[:, :, None]
    if face:
        ink = (60, 30, 80)
        for ex in (0.37, 0.63):
            cv2.ellipse(rgb, (int(ex * S), int(0.5 * S)), (max(1, int(0.042 * S)), max(1, int(0.058 * S))), 0, 0, 360,
                        ink, -1, cv2.LINE_AA)
            cv2.circle(rgb, (int((ex + 0.015) * S), int(0.48 * S)), max(1, int(0.015 * S)), (255, 255, 255), -1,
                       cv2.LINE_AA)
        blush = np.zeros((S, S), np.float32)
        for bx in (0.26, 0.74):
            cv2.ellipse(blush, (int(bx * S), int(0.61 * S)), (int(0.07 * S), int(0.04 * S)), 0, 0, 360, 0.55, -1,
                        cv2.LINE_AA)
        rgb = rgb * (1 - blush[:, :, None]) + np.array((170, 120, 255), np.float32) * blush[:, :, None]
        cv2.ellipse(rgb, (int(0.5 * S), int(0.58 * S)), (max(1, int(0.045 * S)), max(1, int(0.032 * S))), 0, 0, 180,
                    ink, max(1, S // 60), cv2.LINE_AA)
    rgb = np.clip(rgb, 0, 255) * A[:, :, None]
    return rgb.astype(np.float32), A


class Teks:
    """Tulisan TTF (Pillow) disimpan sebagai sprite supaya cepat. Tanpa font: huruf OpenCV."""

    def __init__(self):
        self.cache = {}
        self.fonts = {}

    def _font(self, kind, px):
        key = (kind, px)
        if key not in self.fonts:
            f = None
            try:
                from PIL import ImageFont
                for path in (FONT_JUDUL if kind == "judul" else FONT_TEBAL):
                    if os.path.isfile(path):
                        f = ImageFont.truetype(path, px)
                        break
            except Exception:
                f = None
            self.fonts[key] = f
        return self.fonts[key]

    def sprite(self, text, px, color, kind="tebal", glow=None):
        key = (text, px, color, kind, glow)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        font = self._font(kind, px)
        if font is None:
            return None
        from PIL import Image, ImageDraw
        x0, y0, x1, y1 = font.getbbox(text)
        pad = int(px * (0.5 if glow else 0.18)) + 2
        W, H = x1 - x0 + 2 * pad, y1 - y0 + 2 * pad
        im = Image.new("L", (W, H), 0)
        ImageDraw.Draw(im).text((pad - x0, pad - y0), text, font=font, fill=255)
        A = np.asarray(im, np.float32) / 255
        P = np.zeros((H, W, 3), np.float32)
        a = np.zeros((H, W), np.float32)
        if glow is not None:
            G = np.clip(cv2.GaussianBlur(A, (0, 0), px * 0.22) * 1.8, 0, 1)
            P += np.array(glow, np.float32) * G[:, :, None]
            a = G.copy()
        r = max(1, px // 14)
        O = cv2.dilate(A, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        P *= (1 - O)[:, :, None]
        a = O + a * (1 - O)
        P = np.array(color, np.float32) * A[:, :, None] + P * (1 - A)[:, :, None]
        a = A + a * (1 - A)
        if len(self.cache) > 300:
            self.cache.clear()
        self.cache[key] = to_sprite(P, a)
        return self.cache[key]

    def draw(self, img, text, x, y, px, color, kind="tebal", glow=None, op=1.0, center=False):
        """Gambar teks; (x, y) = kiri atas, atau titik tengah kalau center=True. Kembalikan lebar."""
        spr = self.sprite(text, px, color, kind, glow)
        if spr is None:
            sc = px / 30
            tw, th = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)[0]
            ox, oy = (int(x - tw / 2), int(y + th / 2)) if center else (int(x), int(y + th))
            cv2.putText(img, text, (ox, oy), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(img, text, (ox, oy), cv2.FONT_HERSHEY_SIMPLEX, sc, color, 2, cv2.LINE_AA)
            return tw
        P, a = spr
        if center:
            x, y = x - a.shape[1] / 2, y - a.shape[0] / 2
        blit(img, P, a, int(x), int(y), op)
        return a.shape[1]


# ---------------------------------------------------------------------
# Suara (dibuat dengan numpy)
# ---------------------------------------------------------------------

def _t(n):
    return np.arange(n, dtype=np.float32) / SR


def _filt(x, lo=None, hi=None, order=2):
    """Saring frekuensi lewat FFT (melingkar, jadi loop tetap mulus)."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    g = np.ones_like(f)
    if hi:
        g /= np.sqrt(1 + (f / hi) ** (2 * order))
    if lo:
        g /= np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** (2 * order))
    return np.fft.irfft(X * g, len(x)).astype(np.float32)


def _norm(x, peak):
    m = float(np.abs(x).max())
    return (x / m * peak).astype(np.float32) if m > 0 else x.astype(np.float32)


def _place(buf, sig, start):
    """Tambahkan sig ke buf mulai start; ekor yang lewat ujung disambung ke awal (loop mulus)."""
    n = len(buf)
    i = start % n
    k = min(len(sig), n - i)
    buf[i:i + k] += sig[:k]
    rest = sig[k:]
    while len(rest):
        k = min(len(rest), n)
        buf[:k] += rest[:k]
        rest = rest[k:]


def _noise(rng, n):
    return rng.uniform(-1, 1, n).astype(np.float32)


def _osc(freq, n, harm=8, odd=False):
    t = _t(n)
    out = np.zeros(n, np.float32)
    ks = range(1, 2 * harm, 2) if odd else range(1, harm + 1)
    for k in ks:
        if freq * k < SR / 2.2:
            out += np.sin(2 * np.pi * freq * k * t) / k
    return out


def buat_suara(rng):
    S = {}
    # --- loop: hujan ---
    n = SR * 6
    rain = _filt(_noise(rng, n), 300, 7000) + 0.6 * _filt(_noise(rng, n), 60, 400)
    am = _filt(_noise(rng, n), hi=2)
    rain *= 1 + 0.3 * am / max(1e-6, np.abs(am).max())
    drops = np.zeros(n, np.float32)
    drops[rng.integers(0, n, 1200)] = rng.uniform(-1, 1, 1200)
    rain += _norm(_filt(drops, 2000, 9000), 0.5)
    S["hujan"] = [_norm(rain, 0.38)]
    # --- loop: api ---
    n = SR * 4
    roar = _norm(_filt(_noise(rng, n), 40, 350), 1.0)
    am = _filt(_noise(rng, n), hi=4)
    roar *= 0.75 + 0.25 * am / max(1e-6, np.abs(am).max())
    cr = np.zeros(n, np.float32)
    cr[rng.integers(0, n, 240)] = rng.uniform(-1, 1, 240) ** 3
    fire = roar + 0.12 * _norm(_filt(_noise(rng, n), 1500, 6000), 1) + 0.7 * _norm(_filt(cr, 800, 7000), 1)
    S["api"] = [_norm(fire, 0.42)]
    # --- loop: listrik (300 putaran 100 Hz dalam 3 detik -> sambungan mulus) ---
    n = SR * 3
    gate = _filt(_noise(rng, n), hi=12)
    gate = 0.55 + 0.45 * np.clip(gate / max(1e-6, np.abs(gate).max()) * 2, -1, 1)
    buzz = _osc(100, n, 14) * gate
    cr = np.zeros(n, np.float32)
    cr[rng.integers(0, n, 150)] = rng.uniform(-1, 1, 150)
    elec = 0.4 * buzz + 0.25 * _norm(_filt(_noise(rng, n), 2500, 9000), 1) * (gate > 0.75) + _norm(_filt(cr, 1500, 9000), 0.8)
    S["listrik"] = [_norm(elec, 0.32)]
    # --- loop: disko (4 birama, grid 1/16 tepat supaya bisa diulang tanpa jeda) ---
    step = round(60 / BPM / 4 * SR)
    n = step * 64
    mix = np.zeros(n, np.float32)

    def env_t(L):
        return _t(int(L * SR))

    t = env_t(0.4)
    f = 48 + 120 * np.exp(-t * 30)
    kick = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 6.5) + 0.3 * _noise(rng, len(t)) * np.exp(-t * 400)
    t = env_t(0.25)
    clap_env = sum(np.exp(-(t - dl) * 90) * (t >= dl) for dl in (0, 0.011, 0.022)) + 0.5 * np.exp(-t * 18)
    clap = _filt(_noise(rng, len(t)) * clap_env, 800, 4000)
    clap = _norm(clap, 0.7)
    t = env_t(0.18)
    ohat = _norm(_filt(_noise(rng, len(t)) * np.exp(-t * 18), 7000), 1)
    t = env_t(0.05)
    chat = _norm(_filt(_noise(rng, len(t)) * np.exp(-t * 70), 7000), 1)
    roots = [55.0, 43.65, 65.41, 49.0]  # Am, F, C, G
    chords = [[440, 523.25, 659.25], [349.23, 440, 523.25], [392, 523.25, 659.25], [392, 493.88, 587.33]]
    pattern = [0, 1, 2, 1, 2, 1, 0, 1, 0, 1, 2, 1, 2, 1, 0, 2]
    for bar in range(4):
        for beat in range(4):
            s0 = (bar * 16 + beat * 4) * step
            _place(mix, kick, s0)
            if beat in (1, 3):
                _place(mix, clap * 0.6, s0)
            _place(mix, ohat * 0.22, s0 + 2 * step)
            for k16 in (1, 3):
                _place(mix, chat * 0.1, s0 + k16 * step)
            for k8, oct_ in ((0, 1), (2, 2)):
                L = int(0.2 * SR)
                tt = _t(L)
                bass = _osc(roots[bar] * oct_, L, 8) * (1 - np.exp(-tt * 300)) * np.exp(-tt * 9)
                _place(mix, bass * (0.22 if k8 == 0 else 0.32), s0 + k8 * step)
        for i in range(16):
            fq = chords[bar][pattern[i] % 3] * (2 if i >= 8 else 1)
            L = int(0.16 * SR)
            tt = _t(L)
            _place(mix, _osc(fq, L, 4, odd=True) * np.exp(-tt * 22) * 0.07, (bar * 16 + i) * step)
        L = step * 16
        tt = _t(L)
        pad = sum(_osc(fq * 0.5 * dt_, L, 6) for fq in chords[bar] for dt_ in (0.997, 1.003))
        pad *= np.minimum(1, tt / 0.3) * np.minimum(1, (tt[-1] - tt) / 0.2)
        _place(mix, _filt(pad.astype(np.float32), hi=1400) * 0.035, bar * 16 * step)
    S["disko"] = [_norm(np.tanh(mix * 1.2), 0.8)]
    # --- sekali bunyi ---
    S["guntur"] = []
    for _ in range(3):
        n = int(SR * 4.5)
        t = _t(n)
        env = (1 - np.exp(-t * 12)) * np.exp(-t * 1.1)
        for _k in range(int(rng.integers(2, 5))):
            c = rng.uniform(0.15, 2.2)
            env += rng.uniform(0.3, 0.8) * np.exp(-((t - c) / rng.uniform(0.08, 0.3)) ** 2) * np.exp(-t * 0.8)
        y = (_norm(_filt(_noise(rng, n), 25, 140), 1) * env + 0.5 * _norm(_filt(_noise(rng, n), 100, 900), 1) * env
             * np.exp(-t * 2) + 0.6 * _filt(_noise(rng, n), 600, 8000) * np.exp(-t * 30))
        S["guntur"].append(_norm(y, 0.95))
    n = int(SR * 0.9)
    t = _t(n)
    S["kilat"] = [_norm(_filt(_noise(rng, n), 300) * np.exp(-t * 16)
                        + 0.4 * _filt(_noise(rng, n), 3000) * np.exp(-t * 5), 0.85) for _ in range(2)]
    S["zap"] = []
    for _ in range(4):
        n = int(SR * 0.2)
        t = _t(n)
        f = rng.uniform(1800, 3200) * np.exp(-t * 15) + 200
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 20) + 0.5 * _filt(_noise(rng, n), 2000, 8000) * np.exp(-t * 30)
        S["zap"].append(_norm(y, 0.55))
    S["pop"] = []
    for f0 in (520, 610, 700, 800, 900):
        n = int(SR * 0.1)
        t = _t(n)
        f = f0 * (1 + 1.2 * (1 - np.exp(-t * 40)))
        S["pop"].append(_norm(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 35) * (1 - np.exp(-t * 800)), 0.5))
    n = int(SR * 1.6)
    t = _t(n)
    ch = np.zeros(n, np.float32)
    for i, fq in enumerate((1046.5, 1318.5, 1568.0, 2093.0)):
        L = n - int(i * 0.07 * SR)
        tt = _t(L)
        ch[n - L:] += np.sin(2 * np.pi * fq * tt) * np.exp(-tt * 3) + 0.3 * np.sin(2 * np.pi * fq * 2.76 * tt) * np.exp(-tt * 6)
    S["chime"] = [_norm(ch, 0.5)]
    n = int(SR * 0.6)
    t = _t(n)
    f = 120 * np.exp(t * math.log(15) / 0.6)
    ph = 2 * np.pi * np.cumsum(f) / SR
    S["zwoop"] = [_norm((np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph)) * np.sin(np.pi * t / 0.6) ** 0.5, 0.45)]
    n = int(SR * 1.2)
    t = _t(n)
    env = np.where(t < 0.5, (t / 0.5) ** 2, np.exp(-(t - 0.5) * 5))
    S["whoosh"] = [_norm(_filt(_noise(rng, n), 150, 2500) * env + 0.4 * np.sin(2 * np.pi * 60 * t) * env, 0.6)]
    n = int(SR * 2.0)
    t = _t(n)
    f = 35 + 90 * np.exp(-t * 8)
    S["max"] = [_norm(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.2)
                      + 0.6 * _norm(_filt(_noise(rng, n), hi=1500), 1) * np.exp(-t * 7), 0.95)]
    return S


class Mixer:
    """Pencampur suara: 4 loop (volume naik-turun halus) + suara sekali bunyi, lewat satu stream sounddevice."""
    LOOPS = ("hujan", "disko", "api", "listrik")

    def __init__(self):
        self.ok = False
        self.lock = threading.Lock()
        self.loops, self.shots, self.voices = {}, {}, []
        self.pos = dict.fromkeys(self.LOOPS, 0)
        self.gain = dict.fromkeys(self.LOOPS, 0.0)
        self.target = dict.fromkeys(self.LOOPS, 0.0)
        self.master = VOLUME
        self.rng = np.random.default_rng()
        self.stream = None
        try:
            import sounddevice as sd
            self.stream = sd.OutputStream(samplerate=SR, channels=1, dtype="float32", blocksize=512,
                                          callback=self._cb)
            self.stream.start()
            self.ok = True
        except Exception as e:
            print("Suara mode EFEK tidak tersedia:", e)
        if self.ok:
            threading.Thread(target=self._build, daemon=True).start()

    def _build(self):
        s = buat_suara(np.random.default_rng(3))
        loops = {n: s.pop(n)[0] for n in self.LOOPS}
        with self.lock:
            self.loops, self.shots = loops, s

    def ready(self):
        return bool(self.loops)

    def time(self, name):
        return self.pos[name] / SR

    def play(self, name, gain=1.0, delay=0.0):
        v = self.shots.get(name)
        if not self.ok or not v or self.master <= 0:
            return
        s = v[int(self.rng.integers(len(v)))]
        with self.lock:
            self.voices.append([s, -int(delay * SR), gain])
            if len(self.voices) > 20:
                self.voices = self.voices[-20:]

    def _cb(self, outdata, frames, time_info, status):
        out = np.zeros(frames, np.float32)
        with self.lock:
            for n, s in self.loops.items():
                g0, g1 = self.gain[n], self.target[n]
                if g0 < 1e-4 and g1 < 1e-4:
                    self.gain[n], self.pos[n] = 0.0, 0  # loop diam: mulai lagi dari awal (ketukan 1) nanti
                    continue
                ge = g0 + (g1 - g0) * min(1.0, frames / (SR * 0.25))
                idx = (self.pos[n] + np.arange(frames)) % len(s)
                out += s[idx] * np.linspace(g0, ge, frames, dtype=np.float32)
                self.pos[n] = (self.pos[n] + frames) % len(s)
                self.gain[n] = ge
            keep = []
            for v in self.voices:
                samples, pos, gain = v
                start = 0
                if pos < 0:
                    if -pos >= frames:
                        v[1] += frames
                        keep.append(v)
                        continue
                    start, pos = -pos, 0
                k = min(frames - start, len(samples) - pos)
                if k > 0:
                    out[start:start + k] += samples[pos:pos + k] * gain
                v[1] = pos + max(k, 0)
                if v[1] < len(samples):
                    keep.append(v)
            self.voices = keep
        outdata[:, 0] = np.tanh(out * self.master)

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None


# ---------------------------------------------------------------------
# Efek
# ---------------------------------------------------------------------

def flicker(a):
    """Kedip petir: nyala - redup - nyala lagi - memudar."""
    for t1, v in ((0.05, 1.0), (0.09, 0.2), (0.15, 0.9), (0.2, 0.25), (0.26, 0.7)):
        if a < t1:
            return v
    return max(0.0, 0.7 * (1 - (a - 0.26) / 0.3))


class Badai:
    def __init__(self, rng):
        self.rng = rng
        n = JUMLAH_HUJAN * 2
        self.u = rng.random(n).astype(np.float32)
        self.v = (rng.random(n) * 1.1 - 0.1).astype(np.float32)
        self.z = (rng.random(n) ** 1.3).astype(np.float32)
        self.strikes = []
        self.next = 0.0
        self.splash = np.zeros((0, 5), np.float32)  # x, y, vx, vy, umur (px layar penuh)
        self.cloud = None

    def render(self, c, lv, mx, on, hands, play):
        rng, w, h, k, dt = self.rng, c.w, c.h, c.k, c.dt
        S = h / 720
        n = int(JUMLAH_HUJAN * (1 + mx))
        u, v, z = self.u[:n], self.v[:n], self.z[:n]
        sp = (1.0 + 1.7 * z) * (1 + 0.3 * mx)
        wind = 0.1 + 0.05 * math.sin(c.now * 0.7) + 0.08 * mx
        v += sp * dt
        u += sp * dt * wind * h / w
        # butir terdekat yang mengenai badan / dasar layar -> percikan
        near = z > 0.78
        ui = np.clip((u * c.w2).astype(np.int32), 0, c.w2 - 1)
        vi = np.clip((v * c.h2).astype(np.int32), 0, c.h2 - 1)
        hit = near & (v > 0.12) & (v < 1.0) & c.body[vi, ui]
        hit |= near & (v >= 0.985)
        if on and np.any(hit):
            hx, hy = u[hit] * w, np.minimum(v[hit], 0.985) * h
            m = len(hx)
            reps = 3
            sx, sy = np.repeat(hx, reps), np.repeat(hy, reps)
            vx = rng.normal(0, 110, m * reps) * S
            vy = -rng.uniform(120, 330, m * reps) * S
            new = np.stack([sx, sy, vx, vy, np.zeros(m * reps)], 1).astype(np.float32)
            self.splash = np.concatenate([self.splash, new])[-700:]
        reset = (v > 1.02) | hit
        if not on:
            reset[:] = False  # efek memudar: hujan yang tersisa jatuh habis, tidak diisi ulang
        cnt = int(reset.sum())
        if cnt:
            v[reset] = -rng.random(cnt).astype(np.float32) * 0.15
            u[reset] = (rng.random(cnt) * 1.25 - 0.25).astype(np.float32)
        u[u > 1.05] -= 1.25
        # gambar 3 lapis (jauh & tengah di belakang badan, dekat di depan)
        L = (0.025 + 0.07 * z) * (1 + 0.4 * mx)
        x1, y1 = u * w * k, v * h * k
        y0 = y1 - L * h * k
        x0 = x1 - L * h * k * wind
        segs = np.stack([np.stack([x0, y0], 1), np.stack([x1, y1], 1)], 1).astype(np.int32)
        thick = max(1, int(round(c.w2 / 700)))
        for lo, hi, layer, col, th in ((0, 0.45, c.bg, 70, 1), (0.45, 0.78, c.bg, 125, thick), (0.78, 1.01, c.fg, 150, thick + 1)):
            sel = (z >= lo) & (z < hi) & (v > -0.05)
            if np.any(sel):
                cv2.polylines(layer, segs[sel], False, (col * lv, col * 0.93 * lv, col * 0.82 * lv), th, cv2.LINE_AA)
        # percikan air
        sp_ = self.splash
        if len(sp_):
            sp_[:, 4] += dt
            sp_[:, 3] += 1500 * S * dt
            sp_[:, 0] += sp_[:, 2] * dt
            sp_[:, 1] += sp_[:, 3] * dt
            sp_ = sp_[sp_[:, 4] < 0.28]
            self.splash = sp_
            if len(sp_):
                a = np.stack([sp_[:, 0], sp_[:, 1]], 1) * k
                b = a - np.stack([sp_[:, 2], sp_[:, 3]], 1) * 0.012 * k
                cv2.polylines(c.fg, np.stack([a, b], 1).astype(np.int32), False, C((210, 200, 190), lv), 1, cv2.LINE_AA)
        # awan tipis bergerak di langit (belakang), dihitung di 1/4 resolusi
        qh, qw = max(2, c.h2 // 4), max(2, c.w2 // 4)
        if self.cloud is None or self.cloud.shape != (qh, qw):
            cl = fbm(rng, qh, qw, 4, 3)
            fall = np.exp(-np.linspace(0, 1, qh, dtype=np.float32) / 0.35)[:, None]
            self.cloud = np.clip(cl * 1.6 - 0.45, 0, 1) * fall
        cloud = np.roll(self.cloud, int(c.now * qw * 0.01) % qw, axis=1)
        c.add_bg(cloud[:, :, None] * (np.array((60, 45, 35), np.float32) * lv))
        # petir
        if on and lv > 0.7 and c.now >= self.next:
            self.next = c.now + rng.uniform(1.3, 3.6) / (1 + 1.4 * mx)
            thumbs = [p[4] for p in hands or []]
            front = bool(thumbs) and rng.random() < 0.3 + 0.3 * mx
            x0_ = rng.uniform(0.1, 0.9) * w
            if front:
                b = thumbs[int(rng.integers(len(thumbs)))]
                x0_ = float(np.clip(b[0] + rng.uniform(-0.25, 0.25) * w, 0.05 * w, 0.95 * w))
            else:
                b = (float(np.clip(x0_ + rng.uniform(-0.25, 0.25) * w, 0, w)), rng.uniform(0.5, 0.95) * h)
            bolts = make_bolt(rng, (x0_, -0.03 * h), b, 0.24, 6, int(rng.integers(2, 5)))
            self.strikes.append([c.now, bolts, front, x0_ / w, b])
            play("kilat", 0.75 if front else 0.45)
            play("guntur", 0.9, rng.uniform(0.05, 0.45))
            if front or mx > 0.5:
                c.shake = max(c.shake, 0.55 if front else 0.35)
        keep = []
        for s_ in self.strikes:
            t0, bolts, front, xr, b = s_
            age = c.now - t0
            if age > 0.6:
                continue
            keep.append(s_)
            f = flicker(age)
            layer = c.fg if front else c.bg
            draw_bolts(layer, bolts, k, (255, 170, 120), (255, 240, 230), f * lv, max(3, int(c.w2 / 110)), max(1, int(c.w2 / 400)))
            c.flash_bg += np.array((100, 88, 80), np.float32) * f * lv
            c.add_all += np.array((28, 22, 18), np.float32) * f * lv
            gx = np.exp(-((np.arange(qw, dtype=np.float32) / qw - xr) / 0.3) ** 2)
            c.add_bg(self.cloud[:, :, None] * gx[None, :, None] * (np.array((255, 220, 200), np.float32) * 0.9 * f * lv))
            if front and age < 0.3:  # percikan api di tangan yang tersambar
                bx, by = b[0] * k, b[1] * k
                for _ in range(10):
                    a = rng.uniform(0, 2 * math.pi)
                    r = rng.uniform(0.02, 0.07) * c.h2
                    cv2.line(c.fg, (int(bx), int(by)), (int(bx + r * math.cos(a)), int(by + r * math.sin(a))),
                             C((200, 240, 255), f * lv), 1, cv2.LINE_AA)
        self.strikes = keep


class Cinta:
    def __init__(self, rng):
        self.rng = rng
        self.base = None
        self.cache = {}
        self.hearts = []    # [x, y, vx, vy, ukuran, sudut, putar, varian, t0, umur, mode, fase]
        self.sparkles = []  # [x, y, vx, vy, t0, umur, warna]
        self.rings = []     # [x, y, t0, r]
        self.bokeh = rng.random((26, 4))
        self.acc = self.acc2 = 0.0
        self.last_pop = 0.0

    def _sprite(self, var, size, ang):
        if self.base is None:
            self.base = [make_heart(192, HATI_WARNA[i % 5], i >= 5) for i in range(10)] + [make_heart(320, (90, 50, 245), False)]
        sz = max(8, int(round(size / 4)) * 4)
        an = int(round(ang / 8)) * 8
        key = (var, sz, an)
        hit = self.cache.get(key)
        if hit is None:
            P0, A0 = self.base[var]
            P = cv2.resize(P0, (sz, sz), interpolation=cv2.INTER_AREA)
            A = cv2.resize(A0, (sz, sz), interpolation=cv2.INTER_AREA)
            if an:
                D = int(sz * 1.42) + 2
                o = (D - sz) // 2
                # geser sprite ke tengah kanvas DxD, lalu putar di titik tengah kanvas
                R = cv2.getRotationMatrix2D((D / 2, D / 2), an, 1.0)
                full = R @ np.array([[1, 0, o], [0, 1, o], [0, 0, 1]], np.float64)
                P = cv2.warpAffine(P, full, (D, D), flags=cv2.INTER_LINEAR)
                A = cv2.warpAffine(A, full, (D, D), flags=cv2.INTER_LINEAR)
            hit = to_sprite(P, A)
            if len(self.cache) > 900:
                self.cache.clear()
            self.cache[key] = hit
        return hit

    def _pop(self, hrt, now, play):
        x, y, size = hrt[0], hrt[1], hrt[4]
        for i in range(7):
            a = i * 2 * math.pi / 7 + self.rng.uniform(-0.3, 0.3)
            spd = self.rng.uniform(0.6, 1.4) * size * 3
            self.sparkles.append([x, y, math.cos(a) * spd, math.sin(a) * spd, now, 0.45, HATI_WARNA[hrt[7] % 5]])
        self.rings.append([x, y, now, size * 0.5])
        if now - self.last_pop > 0.07:
            self.last_pop = now
            play("pop", 0.3)

    def render(self, c, lv, mx, on, hands, heart, play):
        rng, now, dt, w, h = self.rng, c.now, c.dt, c.w, c.h
        S = h / 720
        k = c.k
        if on and lv > 0.2:
            if mx < 0.5:
                src = [(((p[4][0] + p[8][0]) / 2, (p[4][1] + p[8][1]) / 2 - 0.15 * hsize(p)), hsize(p)) for p in hands or []]
                self.acc += dt * 11 * len(src)
                while self.acc >= 1 and src:
                    self.acc -= 1
                    (x, y), s = src[int(rng.integers(len(src)))]
                    self.hearts.append([x, y, rng.normal(0, 70) * S, -rng.uniform(170, 320) * S,
                                        rng.uniform(0.05, 0.095) * h, rng.normal(0, 12), rng.normal(0, 30),
                                        int(rng.integers(10)), now, rng.uniform(1.8, 3.2), 0, rng.uniform(0, 6.3)])
            elif heart is not None:
                (cx, cy), size = heart
                self.acc += dt * 34
                while self.acc >= 1:
                    self.acc -= 1
                    a = rng.uniform(0, 2 * math.pi)
                    spd = rng.uniform(380, 950) * S
                    self.hearts.append([cx, cy, math.cos(a) * spd, math.sin(a) * spd - 150 * S,
                                        rng.uniform(0.045, 0.12) * h, rng.normal(0, 15), rng.normal(0, 60),
                                        int(rng.integers(10)), now, rng.uniform(1.4, 2.6), 1, rng.uniform(0, 6.3)])
                self.acc2 += dt * 9
                while self.acc2 >= 1:
                    self.acc2 -= 1
                    self.hearts.append([rng.uniform(0, w), -0.08 * h, rng.normal(0, 30) * S, rng.uniform(150, 260) * S,
                                        rng.uniform(0.04, 0.09) * h, rng.normal(0, 15), rng.normal(0, 40),
                                        int(rng.integers(10)), now, 7.0, 2, rng.uniform(0, 6.3)])
        # gerak hati
        keep = []
        for hr in self.hearts:
            age = now - hr[8]
            if hr[10] == 0:
                hr[2] *= math.exp(-dt * 0.8)
                hr[0] += hr[2] * dt + math.cos(age * 3 + hr[11]) * 45 * S * dt
                hr[1] += hr[3] * dt
            elif hr[10] == 1:
                dmp = math.exp(-dt * 2.4)
                hr[2] *= dmp
                hr[3] = hr[3] * dmp - 90 * S * dt
                hr[0] += hr[2] * dt
                hr[1] += hr[3] * dt
            else:
                hr[0] += (hr[2] + math.sin(age * 2 + hr[11]) * 50 * S) * dt
                hr[1] += hr[3] * dt
            hr[5] += hr[6] * dt
            off = hr[1] > h * 1.15 or hr[1] < -0.3 * h or hr[0] < -0.2 * w or hr[0] > 1.2 * w
            if age > hr[9] and not off:
                self._pop(hr, now, play)
            elif not off:
                keep.append(hr)
        if len(keep) > MAKS_HATI:
            for hr in keep[:len(keep) - MAKS_HATI]:
                self._pop(hr, now, play)
            keep = keep[len(keep) - MAKS_HATI:]
        self.hearts = keep
        # latar: sinar berputar di belakang hati besar + bokeh merah muda (di belakang badan)
        if mx > 0.02 and heart is not None:
            (cx, cy), size = heart
            X, Y = cx * k, cy * k
            R = math.hypot(c.w2, c.h2)
            for i in range(14):
                a0 = now * 0.4 + i * 2 * math.pi / 14
                p = np.array([[X, Y], [X + R * math.cos(a0 - 0.07), Y + R * math.sin(a0 - 0.07)],
                              [X + R * math.cos(a0 + 0.07), Y + R * math.sin(a0 + 0.07)]], np.int32)
                cv2.fillConvexPoly(c.bg, p, C((190, 110, 255), 0.17 * lv * mx), cv2.LINE_AA)
            cv2.circle(c.fg, (int(X), int(Y)), int(size * k * 1.1), C((170, 90, 255), 0.35 * lv * mx), -1, cv2.LINE_AA)
        for bu, bv, br, ph in self.bokeh:
            y = ((bv - now * 0.03 * (0.5 + br)) % 1.2 - 0.1) * c.h2
            x = (bu + 0.03 * math.sin(now * 0.5 + ph * 6)) * c.w2
            col = (200, 110, 255) if ph < 0.5 else (255, 140, 210)
            cv2.circle(c.bg, (int(x), int(y)), int((0.02 + 0.05 * br) * c.h2), C(col, 0.16 * lv), -1, cv2.LINE_AA)
        # kilau & cincin letupan (depan)
        keep = []
        for sp in self.sparkles:
            e = (now - sp[4]) / sp[5]
            if e >= 1:
                continue
            keep.append(sp)
            sp[0] += sp[2] * dt
            sp[1] += sp[3] * dt
            sp[2] *= math.exp(-dt * 4)
            sp[3] *= math.exp(-dt * 4)
            x, y = sp[0] * k, sp[1] * k
            r = max(2, int(0.012 * c.h2 * (1 - e)))
            col = C(sp[6], 1.3 * (1 - e) * lv)
            cv2.line(c.fg, (int(x - r), int(y)), (int(x + r), int(y)), col, 1, cv2.LINE_AA)
            cv2.line(c.fg, (int(x), int(y - r)), (int(x), int(y + r)), col, 1, cv2.LINE_AA)
            cv2.circle(c.fg, (int(x), int(y)), max(1, r // 3), C((255, 255, 255), (1 - e) * lv), -1, cv2.LINE_AA)
        self.sparkles = keep[-300:]
        keep = []
        for rg in self.rings:
            e = (now - rg[2]) / 0.3
            if e < 1:
                keep.append(rg)
                cv2.circle(c.fg, (int(rg[0] * k), int(rg[1] * k)), int(rg[3] * k * (0.6 + 1.2 * e)),
                           C((230, 190, 255), (1 - e) * lv), max(1, int(3 * (1 - e))), cv2.LINE_AA)
        self.rings = keep

    def draw_sprites(self, img, now, lv, mx, heart):
        if mx > 0.02 and heart is not None:
            (cx, cy), size = heart
            p = now % 0.9
            beat = math.exp(-(p / 0.06) ** 2) + 0.6 * math.exp(-((p - 0.22) / 0.06) ** 2)
            bs = size * 2.1 * (1 + 0.12 * beat) * (0.4 + 0.6 * mx)
            P, A = self._sprite(10, bs, 0)
            blit(img, P, A, int(cx - A.shape[1] / 2), int(cy - A.shape[0] / 2), lv * mx)
        for hr in sorted(self.hearts, key=lambda q: q[4]):
            age = now - hr[8]
            g = min(1.0, age / 0.22)
            g = 1 + 2.7 * (g - 1) ** 3 + 1.7 * (g - 1) ** 2  # muncul membesar dengan sedikit memantul
            size = hr[4] * max(0.15, g)
            P, A = self._sprite(hr[7], size, hr[5])
            blit(img, P, A, int(hr[0] - A.shape[1] / 2), int(hr[1] - A.shape[0] / 2), lv)


class Disko:
    def __init__(self, rng):
        self.rng = rng
        self.slon = rng.uniform(0, 2 * math.pi, 80)
        self.slat = rng.uniform(0.0, 1.0, 80)
        self.haze = None

    def render(self, c, lv, mx, on, hands, beat_t):
        now, k = c.now, c.k
        beat = beat_t * BPM / 60
        ph = beat % 1
        bar = int(beat // 4)
        kick = math.exp(-ph * 5)
        w2, h2 = c.w2, c.h2
        R = math.hypot(w2, h2) * 1.6
        gw = max(3, int(w2 / 130))
        col_main = PALET[bar % len(PALET)]
        # asap / kabut di bawah (diterangi warna laser), dihitung di 1/4 resolusi
        qh, qw = max(2, h2 // 4), max(2, w2 // 4)
        if self.haze is None or self.haze.shape != (qh, qw):
            hz = fbm(self.rng, qh, qw, 4, 3)
            fade = np.clip((np.linspace(0, 1, qh, dtype=np.float32) - 0.25) / 0.75, 0, 1)[:, None]
            self.haze = np.clip(hz * 1.5 - 0.35, 0, 1) * fade
        hz = np.roll(self.haze, int(now * qw * 0.03) % qw, axis=1)
        mixc = (np.array(col_main, np.float32) * 0.6 + np.array(PALET[(bar + 2) % len(PALET)], np.float32) * 0.4)
        c.add_bg(hz[:, :, None] * (mixc * (0.13 + 0.1 * kick) * lv))
        # laser dari pemancar di atas (MAX: juga dari bawah)
        em = [(0.03, 0.0), (0.97, 0.0), (0.3, -0.02), (0.7, -0.02)]
        if mx > 0.5:
            em += [(0.0, 1.0), (1.0, 1.0)]
        mode = bar % 4
        for ei, (ex, ey) in enumerate(em):
            ox, oy = ex * w2, ey * h2
            base = math.atan2(h2 * (0.62 if ey < 0.5 else 0.3) - oy, w2 * 0.5 - ox)
            nb = 7 if mx > 0.5 else 5
            spread = math.radians(6 + 5 * math.sin(beat * math.pi / 8 + ei))
            sweep = math.radians(32) * math.sin(beat * math.pi / 4 + ei * 1.7)
            col = PALET[(ei + bar) % len(PALET)]
            for j in range(nb):
                if mode == 1 and int(beat * 4) % nb != j:
                    continue
                if mode == 3 and j % 2 != int(beat) % 2:
                    continue
                a = base + sweep + (j - (nb - 1) / 2) * spread
                p0, p1 = (int(ox), int(oy)), (int(ox + math.cos(a) * R), int(oy + math.sin(a) * R))
                cv2.line(c.bg, p0, p1, C(col, 0.22 * lv * (0.7 + 0.3 * kick)), gw, cv2.LINE_AA)
                cv2.line(c.bg, p0, p1, C(col, 0.95 * lv), 1, cv2.LINE_AA)
        # laser dari jari metal (depan): telunjuk & kelingking
        tips = []
        for hi, p in enumerate(hands or []):
            for tip, pip in ((8, 6), (20, 18)):
                tips.append((p[tip], p[pip], hi))
        for ti, (tip, pip, hi) in enumerate(tips):
            a0 = math.atan2(tip[1] - pip[1], tip[0] - pip[0])
            nb = 3 if mx > 0.5 else 1
            col = PALET[(bar + ti * 2 + 1) % len(PALET)]
            X, Y = tip[0] * k, tip[1] * k
            for j in range(nb):
                a = a0 + (j - (nb - 1) / 2) * math.radians(10) + 0.15 * math.sin(beat * math.pi / 2 + ti)
                p1 = (X + math.cos(a) * R, Y + math.sin(a) * R)
                cv2.line(c.fg, (int(X), int(Y)), (int(p1[0]), int(p1[1])), C(col, 0.3 * lv), gw, cv2.LINE_AA)
                c.crisp.append((np.array([[tip[0], tip[1]], [tip[0] + math.cos(a) * R / k, tip[1] + math.sin(a) * R / k]],
                                         np.int32), C(col, 1.0), 2, lv))
            cv2.circle(c.fg, (int(X), int(Y)), max(3, int(0.012 * h2)), C((255, 255, 255), 0.9 * lv), -1, cv2.LINE_AA)
        if mx > 0.5 and len(hands or []) >= 2:  # jaring laser di antara kedua tangan
            a, b = hands[0], hands[1]
            for i, j in ((8, 8), (20, 20), (8, 20), (20, 8)):
                col = PALET[(bar + i + j) % len(PALET)]
                cv2.line(c.fg, (int(a[i][0] * k), int(a[i][1] * k)), (int(b[j][0] * k), int(b[j][1] * k)),
                         C(col, 0.35 * lv), gw, cv2.LINE_AA)
                c.crisp.append((np.array([a[i], b[j]], np.int32), C(col, 1.0), 2, lv))
        # bola disko
        cx, cy, Rb = w2 * 0.5, h2 * 0.14, h2 * 0.095
        cv2.line(c.bg, (int(cx), 0), (int(cx), int(cy - Rb)), C((120, 120, 120), lv), 1, cv2.LINE_AA)
        cv2.circle(c.bg, (int(cx), int(cy)), int(Rb), C((35, 35, 40), lv), -1, cv2.LINE_AA)
        rot = beat * 0.5
        q = int(beat * 4)
        nlat, nlon = 10, 22
        for i in range(nlat):
            lat = -math.pi / 2 + (i + 0.5) * math.pi / nlat
            cl = math.cos(lat)
            for j in range(nlon):
                lon = j * 2 * math.pi / nlon + rot
                cz = math.cos(lon)
                if cz <= 0.08:
                    continue
                x = cx + Rb * cl * math.sin(lon)
                y = cy + Rb * math.sin(lat)
                r = max(1, int(Rb * 0.075 * math.sqrt(cl * cz)))
                sparkle = ((i * 7 + j * 13 + q) % 6) == 0
                light = (0.25 + 0.75 * cz) * (1.0 if sparkle else 0.4)
                col = (255, 255, 255) if sparkle else col_main
                cv2.circle(c.bg, (int(x), int(y)), r, C(col, light * lv * (0.7 + 0.3 * kick)), -1, cv2.LINE_AA)
        rng_g = np.random.default_rng(q)
        for _ in range(3):  # kilau tajam berbentuk silang
            a = rng_g.uniform(0, 2 * math.pi)
            rr = rng_g.uniform(0.2, 0.9) * Rb
            gx, gy = cx + rr * math.cos(a), cy + rr * math.sin(a)
            L = Rb * 0.9
            for ang in (0, math.pi / 2):
                cv2.line(c.fg, (int(gx - L * math.cos(ang)), int(gy - L * math.sin(ang))),
                         (int(gx + L * math.cos(ang)), int(gy + L * math.sin(ang))), C((255, 255, 255), 0.8 * lv), 1, cv2.LINE_AA)
        # bintik pantulan cermin yang menyapu ruangan (juga mengenai badan)
        lon = self.slon + rot
        vis = np.cos(lon) > 0.15
        xs = (0.5 + 0.8 * np.sin(lon[vis])) * w2
        ys = (0.2 + 0.8 * self.slat[vis]) * h2
        br = np.cos(lon[vis])
        r = max(2, int(w2 * 0.004))
        for x, y, b in zip(xs, ys, br):
            cv2.circle(c.fg, (int(x), int(y)), r, C((230, 230, 255), 0.55 * b * lv), -1, cv2.LINE_AA)
        # cahaya warna berdenyut mengikuti ketukan + strobo saat MAX
        c.add_all += np.array(col_main, np.float32) * 0.09 * kick * lv
        if mx > 0.5 and mode in (0, 2) and ph < 0.06:
            c.add_all += np.array((255, 255, 255), np.float32) * 0.3 * lv * mx


class Listrik:
    def __init__(self, rng):
        self.rng = rng
        self.bolts = []
        self.t = 0.0
        self.fl = 0.0
        self.sparks = []

    def render(self, c, lv, mx, on, hands, play):
        rng, now, k, h = self.rng, c.now, c.k, c.h
        hands = hands or []
        if on and now - self.t > 0.055:
            self.t = now
            self.bolts = []
            for p in hands:
                s = hsize(p)
                tip = p[8]
                a0 = math.atan2(p[8][1] - p[5][1], p[8][0] - p[5][0])
                for _ in range(3 if mx > 0.5 else 2):
                    a = a0 + rng.uniform(-0.45, 0.45)
                    L = rng.uniform(0.5, 1.0) * h
                    self.bolts.append((make_bolt(rng, tip, (tip[0] + L * math.cos(a), tip[1] + L * math.sin(a)), 0.2, 6, 2), 1.0))
                for _ in range(3):  # busur kecil merayap di tangan
                    i1, i2 = rng.choice(21, 2, replace=False)
                    if d(p[i1], p[i2]) > 0.4 * s:
                        self.bolts.append(([(bolt_path(rng, p[i1], p[i2], 0.35, 3), 0.5)], 0.45))
            if mx > 0.5 and len(hands) >= 2:
                self.bolts.append((make_bolt(rng, hands[0][8], hands[1][8], 0.18, 7, 3), 1.4))
                for p in hands:  # sambaran dari langit ke ujung jari
                    if rng.random() < 0.35:
                        top = (p[8][0] + rng.uniform(-0.2, 0.2) * c.w, -0.05 * h)
                        self.bolts.append((make_bolt(rng, top, p[8], 0.22, 6, 2), 1.2))
                if rng.random() < 0.3:
                    c.shake = max(c.shake, 0.25)
            if rng.random() < 0.3 + 0.3 * mx:  # kilat sesekali saja, supaya latar tidak terus pucat
                self.fl = max(self.fl, rng.uniform(0.4, 1.0))
            if rng.random() < 0.45:
                play("zap", 0.3)
            for p in hands:
                for _ in range(4):
                    a = rng.uniform(0, 2 * math.pi)
                    spd = rng.uniform(200, 700) * h / 720
                    self.sparks.append([p[8][0], p[8][1], math.cos(a) * spd, math.sin(a) * spd, now, rng.uniform(0.15, 0.35)])
        if not on and now - self.t > 0.12:
            self.bolts = []  # gestur dilepas: petir padam (jangan membeku di layar)
        gw, cw = max(3, int(c.w2 / 120)), max(1, int(c.w2 / 500))
        for bolts, ws in self.bolts:
            draw_bolts(c.fg, bolts, k, (255, 150, 90), (255, 235, 210), lv * min(1.0, ws), int(gw * ws), cw)
            for pts, w_ in bolts:
                c.crisp.append((pts.astype(np.int32), (255, 250, 240), max(1, int(2 * ws * w_)), lv))
        for p in hands if on else []:
            X, Y = p[8][0] * k, p[8][1] * k
            r = 0.012 * c.h2 * (1.4 + 0.4 * math.sin(now * 40))
            cv2.circle(c.fg, (int(X), int(Y)), int(r * 2.2), C((255, 160, 90), 0.5 * lv), -1, cv2.LINE_AA)
            cv2.circle(c.fg, (int(X), int(Y)), int(r), C((255, 255, 255), lv), -1, cv2.LINE_AA)
        keep = []
        for sp in self.sparks:
            e = (now - sp[4]) / sp[5]
            if e >= 1:
                continue
            keep.append(sp)
            sp[0] += sp[2] * c.dt
            sp[1] += sp[3] * c.dt
            sp[3] += 900 * h / 720 * c.dt
            a = (int(sp[0] * k), int(sp[1] * k))
            b = (int((sp[0] - sp[2] * 0.02) * k), int((sp[1] - sp[3] * 0.02) * k))
            cv2.line(c.fg, a, b, C((255, 230, 200), (1 - e) * lv), 1, cv2.LINE_AA)
        self.sparks = keep[-300:]
        c.flash_bg += np.array((90, 70, 55), np.float32) * self.fl * lv * (1 + 0.5 * mx)
        c.add_all += np.array((18, 13, 10), np.float32) * self.fl * lv
        self.fl *= math.exp(-c.dt * 14)


def _lut(stops):
    xs = [s[0] for s in stops]
    lut = np.zeros((256, 3), np.float32)
    for ch in range(3):
        lut[:, ch] = np.interp(np.arange(256), xs, [s[1][ch] for s in stops])
    return lut


# tone map cahaya: masukan = terang/2 (0-510), keluaran 0-255 yang melandai halus
TONE = np.clip(255 * (1 - np.exp(-np.arange(256) * 2 / 190)) / (1 - math.exp(-510 / 190)) * 1.0, 0, 255).astype(np.uint8)

LUT_API = _lut([(0, (0, 0, 0)), (60, (0, 0, 90)), (120, (0, 60, 230)), (170, (20, 150, 255)),
                (215, (90, 230, 255)), (255, (230, 255, 255))])
LUT_BIRU = _lut([(0, (0, 0, 0)), (60, (110, 20, 0)), (120, (255, 90, 20)), (170, (255, 190, 60)),
                 (215, (255, 240, 170)), (255, (255, 255, 255))])


class Aura:
    def __init__(self, rng):
        self.rng = rng
        self.n1 = self.n2 = None
        self.embers = []  # [x, y, vx, vy, t0, umur, depan]
        self.rings = []
        self.center = None

    def burst(self, now):
        if self.center is not None:
            self.rings.append((self.center, now))

    def render(self, c, lv, mx, on, charge_k, hands, play):
        rng, now, dt = self.rng, c.now, c.dt
        wf, hf = max(2, c.w2 // 2), max(2, c.h2 // 2)
        if self.n1 is None or self.n1.shape != (hf, wf):
            # noise diregangkan ke atas -> bentuk lidah api yang memanjang, bukan gumpalan
            self.n1 = cv2.resize(fbm(rng, max(2, hf // 2), wf, 4, 5), (wf, hf), interpolation=cv2.INTER_LINEAR)
            self.n2 = cv2.resize(fbm(rng, max(2, hf // 2), wf, 3, 10), (wf, hf), interpolation=cv2.INTER_LINEAR)
        m = cv2.resize(c.alpha, (wf, hf), interpolation=cv2.INTER_AREA)
        hands = hands or []
        if m.max() < 0.05 and hands:  # tanpa segmentasi: aura di sekitar tangan saja
            m = np.zeros((hf, wf), np.float32)
            for p in hands:
                hull = cv2.convexHull((np.array(p, np.float32) * 0.5 * c.k).astype(np.int32))
                cv2.fillConvexPoly(m, hull, 1.0, cv2.LINE_AA)
        ck = charge_k
        sig = wf * 0.012 * (1 + 0.8 * ck + 0.5 * mx)
        src = cv2.GaussianBlur(m, (0, 0), sig)
        L = max(3, int(hf * (0.1 + 0.22 * ck + 0.12 * mx)))
        K = np.exp(-np.arange(L, dtype=np.float32) / (L * 0.45))[:, None]
        K /= K.sum()
        rise = cv2.filter2D(src, -1, K, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
        n1 = np.roll(self.n1, -int(now * hf * 0.8) % hf, axis=0)
        n2 = np.roll(self.n2, -int(now * hf * 1.7) % hf, axis=0)
        turb = cv2.pow(n1 * 0.6 + n2 * 0.4, 2.0)
        F = rise * turb * (4.2 + 2.0 * ck + 1.0 * mx) - 0.1
        F = np.clip(F, 0, 1.5) * lv
        lut = (LUT_API * (1 - mx) + LUT_BIRU * mx).astype(np.uint8)
        col = lut[np.clip(F * 175, 0, 255).astype(np.uint8)]
        c.add_bg(cv2.resize(col, (c.w2, c.h2), interpolation=cv2.INTER_LINEAR).astype(np.float32))
        # bara api naik dari tepi badan
        mb = (m > 0.5).astype(np.uint8)
        edge = cv2.dilate(mb, np.ones((5, 5), np.uint8)) - mb
        ys, xs = np.nonzero(edge)
        if len(xs):
            self.center = (float(xs.mean()) / (0.5 * c.k), float(ys.mean()) / (0.5 * c.k))
        if on and len(xs):
            n = int(rng.poisson(dt * (40 + 80 * ck)))
            for i in rng.integers(0, len(xs), n):
                x, y = xs[i] / (0.5 * c.k), ys[i] / (0.5 * c.k)
                self.embers.append([x, y, rng.normal(0, 40), -rng.uniform(150, 420) * c.h / 720, now,
                                    rng.uniform(0.5, 1.3), rng.random() < 0.3])
        keep = []
        ecol = np.array((40, 160, 255), np.float32) * (1 - mx) + np.array((255, 200, 120), np.float32) * mx
        for e in self.embers:
            a = (now - e[4]) / e[5]
            if a >= 1:
                continue
            keep.append(e)
            e[0] += (e[2] + math.sin(now * 6 + e[4] * 10) * 40) * dt
            e[1] += e[3] * dt
            layer = c.fg if e[6] else c.bg
            cv2.circle(layer, (int(e[0] * c.k), int(e[1] * c.k)), max(1, int(c.w2 / 500)), C(ecol, 1.4 * (1 - a) * lv), -1, cv2.LINE_AA)
        self.embers = keep[-500:]
        # MAX: percikan listrik di sepanjang tepi badan
        if mx > 0.3 and len(xs) > 10 and on:
            for _ in range(3):
                i = int(rng.integers(len(xs)))
                cand = rng.integers(0, len(xs), 25)
                dd = np.hypot(xs[cand] - xs[i], ys[cand] - ys[i])
                ok = (dd > 0.04 * hf) & (dd < 0.18 * hf)
                if np.any(ok):
                    j = cand[np.argmax(ok)]
                    a = (xs[i] / (0.5 * c.k), ys[i] / (0.5 * c.k))
                    b = (xs[j] / (0.5 * c.k), ys[j] / (0.5 * c.k))
                    draw_bolts(c.bg, [(bolt_path(rng, a, b, 0.35, 4), 1.0)], c.k, (255, 170, 100), (255, 250, 240),
                               lv * mx, max(2, int(c.w2 / 250)), 1)
        # bola energi di telapak + lingkar isi daya
        for p in hands if on else []:
            (px, py), s = palm(p), hsize(p)
            r = s * (0.25 + 0.3 * ck) * (1 + 0.08 * math.sin(now * 20))
            colp = (40, 170, 255) if mx < 0.5 else (255, 200, 120)
            cv2.circle(c.fg, (int(px * c.k), int(py * c.k)), int(r * c.k * 1.8), C(colp, 0.35 * lv), -1, cv2.LINE_AA)
            cv2.circle(c.fg, (int(px * c.k), int(py * c.k)), int(r * c.k * 0.7), C((255, 255, 255), 0.8 * lv), -1, cv2.LINE_AA)
            if ck < 1:
                c.arcs.append(((px, py), s * 1.1, ck))
        keep = []
        for (cx, cy), t0 in self.rings:
            e = (now - t0) / 0.6
            if e < 1:
                keep.append(((cx, cy), t0))
                cv2.circle(c.fg, (int(cx * c.k), int(cy * c.k)), int(c.h2 * (0.1 + 0.9 * e)),
                           C((255, 230, 180), (1 - e) * lv), max(1, int(8 * (1 - e))), cv2.LINE_AA)
        self.rings = keep
        c.add_all += (np.array((10, 40, 90), np.float32) * (1 - mx) + np.array((80, 40, 10), np.float32) * mx) * lv * (0.4 + 0.6 * ck)


class Efek:
    def __init__(self, sound_on, say):
        self.sound_on = sound_on
        self.say = say
        self.rng = np.random.default_rng()
        self.mixer = None
        self.teks = Teks()
        self.badai, self.cinta = Badai(self.rng), Cinta(self.rng)
        self.disko, self.listrik, self.aura = Disko(self.rng), Listrik(self.rng), Aura(self.rng)
        self.alpha = None
        self.grade_key = self.grade = None
        self.reset()

    def reset(self):
        self.lv = dict.fromkeys(NAMA_EFEK, 0.0)
        self.mx = dict.fromkeys(NAMA_EFEK, 0.0)
        self.active = self.cand = None
        self.cand_t = self.seen = 0.0
        self.max_on, self.max_t, self.max_seen = False, None, 0.0
        self.charge = 0.0
        self.anchor = {}
        self.heart = None
        self.info = []
        self.banner = None
        self.shake = 0.0
        self.dt = 0.0
        self.clock = 0.0
        self.cinta.hearts.clear()
        self.badai.strikes.clear()

    # --- suara ---
    def enter(self, now):
        if self.mixer is None:
            self.mixer = Mixer()

    def leave(self):
        self.reset()
        if self.mixer is not None:
            for n in Mixer.LOOPS:
                self.mixer.target[n] = 0.0

    def close(self):
        if self.mixer is not None:
            self.mixer.close()

    def play(self, name, gain=1.0, delay=0.0):
        if self.mixer is not None and self.sound_on():
            self.mixer.play(name, gain * 0.9, delay)

    # --- logika gestur ---
    def _scene(self, info):
        hands = [x[0] for x in info]
        if len(info) >= 2:
            hh = two_hand_heart(hands[0], hands[1], info[0][2], info[1][2])
            if hh is not None:
                return "cinta", True, hands[:2], hh
            if info[0][3] == "telapak" and info[1][3] == "telapak":
                return "aura", False, hands[:2], None
        found = {}
        for p, _lab, _up, g in info:
            e = GESTUR_EFEK.get(g)
            if e:
                found.setdefault(e, []).append(p)
        if not found:
            return None, False, [], None
        e = self.active if self.active in found else next(iter(found))
        return e, len(found[e]) >= 2, found[e], None

    def update(self, hands, labels, now, dt, w, h):
        self.dt = min(max(dt, 0.0), 0.1)
        self.clock += self.dt
        info = []
        for p, lab in zip(hands, labels):
            up = jari.fingers_up(p)
            info.append([p, lab, up, classify(p, up)])
        cand, is_max, ps, heart = self._scene(info)
        if heart is not None:
            for x in info[:2]:
                x[3] = "hati"
        self.info = info
        if cand != self.cand:
            self.cand, self.cand_t = cand, now
        if cand is not None:
            self.anchor[cand] = ps
            if heart is not None:
                self.heart = heart
        if cand is not None and now - self.cand_t >= TAHAN:
            if cand != self.active:
                self._activate(cand, now)
            self.seen = now
        if self.active is not None and now - self.seen > LEPAS:
            self.active = None
            self.max_on = False
        # MAX: gestur yang sama di dua tangan (aura: tahan sampai penuh)
        if self.active == "aura":
            self.charge = self.charge + self.dt if cand == "aura" else max(0.0, self.charge - self.dt * 1.5)
            want = self.charge >= AURA_MAX
        else:
            self.charge = max(0.0, self.charge - self.dt * 2)
            want = self.active is not None and cand == self.active and is_max
        if want:
            self.max_seen = now
            if self.max_t is None:
                self.max_t = now
            if not self.max_on and (self.active == "aura" or now - self.max_t >= 0.2):
                self.max_on = True
                judul, col = JUDUL[self.active]
                self.banner = (judul + " MAX!", col, now)
                self.play("max", 0.9)
                self.shake = max(self.shake, 0.6)
                if self.active == "aura":
                    self.aura.burst(now)
        else:
            self.max_t = None
            if self.max_on and now - self.max_seen > LEPAS:
                self.max_on = False
        for e in NAMA_EFEK:
            tgt = 1.0 if e == self.active else 0.0
            # memudar pelan saat gestur dilepas, tapi cepat kalau sudah diganti efek lain (hemat & tidak campur aduk)
            rate = 4.0 if tgt > self.lv[e] else (1.6 if self.active is None else 5.0)
            self.lv[e] += (tgt - self.lv[e]) * min(1.0, self.dt * rate)
            if self.lv[e] < 0.015 and tgt == 0:
                self.lv[e] = 0.0
            mt = 1.0 if (e == self.active and self.max_on) else 0.0
            self.mx[e] += (mt - self.mx[e]) * min(1.0, self.dt * 3)
        if self.mixer is not None:
            self.mixer.master = VOLUME if self.sound_on() else 0.0
            lv, mx = self.lv, self.mx
            self.mixer.target["hujan"] = lv["badai"] * (0.7 + 0.3 * mx["badai"])
            self.mixer.target["disko"] = lv["disko"] * 0.8
            self.mixer.target["api"] = lv["aura"] * (0.45 + 0.55 * min(1.0, self.charge / AURA_MAX))
            self.mixer.target["listrik"] = lv["listrik"] * (0.6 + 0.4 * mx["listrik"])

    def _activate(self, e, now):
        self.active = e
        self.max_on, self.max_t = False, None
        self.banner = (JUDUL[e][0], JUDUL[e][1], now)
        self.play(SUARA_MULAI[e], 0.8)
        if e == "badai":
            self.badai.next = now + 0.35
        if e == "aura":
            self.charge = 0.0

    def beat_time(self):
        if self.mixer is not None and self.mixer.ok and self.mixer.ready() and self.sound_on():
            return self.mixer.time("disko")
        return self.clock

    # --- gambar ---
    def _alpha(self, mask, w2, h2):
        if mask is None or not DI_BELAKANG_BADAN:
            self.alpha = None
            return np.zeros((h2, w2), np.float32)
        m = mask[:, :, 0] if mask.ndim == 3 else mask
        # masker bernilai 0 / 255: perkecil dulu (rata-rata), lalu ubah ke 0..1 dengan badan = 1
        v = cv2.resize(m, (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32)
        a = np.abs(v - (255 - BADAN)) / 255
        a = cv2.GaussianBlur(a, (0, 0), 1.0)
        if self.alpha is not None and self.alpha.shape == a.shape:
            a = self.alpha * 0.35 + a * 0.65
        self.alpha = a
        return a

    def _grade(self, img):
        h, w = img.shape[:2]
        key = (w, h) + tuple(round(self.lv[e] * 12) for e in NAMA_EFEK) + tuple(round(self.mx[e] * 5) for e in NAMA_EFEK)
        if key != self.grade_key:
            gh, gw = 45, 80
            yy = np.linspace(0, 1, gh, dtype=np.float32)[:, None, None]
            xx = np.linspace(-1, 1, gw, dtype=np.float32)[None, :, None]
            vig = np.clip(xx ** 2 * 0.6 + ((yy - 0.5) * 2) ** 2 * 0.5, 0, 1)
            G = np.ones((gh, gw, 3), np.float32)
            for e in NAMA_EFEK:
                lv = self.lv[e]
                if lv <= 0:
                    continue
                mult, top, vg, _ = SUASANA[e]
                mm = np.array(mult, np.float32) * (1 - 0.15 * self.mx[e])
                g = mm[None, None, :] * (1 - top * np.exp(-yy / 0.35)) * (1 - vg * vig)
                G *= 1 + (g - 1) * lv
            self.grade = cv2.resize(np.clip(G * 255, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
            self.grade_key = key
        cv2.multiply(img, self.grade, dst=img, scale=1 / 255)
        desat = max(SUASANA[e][3] * self.lv[e] for e in NAMA_EFEK)
        if desat > 0.02:
            gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            cv2.addWeighted(img, 1 - desat, gray, desat, 0, dst=img)

    def _compose(self, c):
        """Gabungkan lapisan cahaya: latar (dihalangi badan) + depan, beri pendar (bloom), lalu tambahkan ke gambar."""
        w2, h2 = c.w2, c.h2
        L = c.bg.astype(np.float32)
        if c.bgf is not None:
            cv2.add(L, c.bgf, dst=L)
        inv = cv2.cvtColor(1 - c.alpha, cv2.COLOR_GRAY2BGR)
        cv2.multiply(L, inv, dst=L)  # latar terhalang badan
        cv2.add(L, c.fg, dst=L, dtype=cv2.CV_32F)
        # pendar dua lapis: dihitung di 1/2 dan 1/8 resolusi (jauh lebih ringan, hasil hampir sama)
        half = cv2.resize(L, (max(1, w2 // 2), max(1, h2 // 2)), interpolation=cv2.INTER_AREA)
        sm = cv2.resize(cv2.GaussianBlur(half, (0, 0), max(1.0, w2 * 0.002)), (w2, h2), interpolation=cv2.INTER_LINEAR)
        q = cv2.resize(half, (max(1, w2 // 8), max(1, h2 // 8)), interpolation=cv2.INTER_AREA)
        big = cv2.resize(cv2.GaussianBlur(q, (0, 0), max(1.0, w2 * 0.0015)), (w2, h2), interpolation=cv2.INTER_LINEAR)
        cv2.scaleAdd(sm, 0.8, L, dst=L)
        cv2.scaleAdd(big, 1.3, L, dst=L)
        # kilat menerangi latar saja (badan jadi siluet); ditambahkan sesudah pendar supaya tidak berlipat
        fb = np.minimum(c.flash_bg, 90)
        if np.any(fb > 0):
            L += inv * fb.reshape(1, 1, 3)
        # tone map: cahaya terang dipadatkan ke 0-255 (lewat tabel), yang sangat pekat memutih
        u8 = cv2.LUT(cv2.convertScaleAbs(L, alpha=0.5), TONE)
        up = cv2.resize(u8, (c.w, c.h), interpolation=cv2.INTER_LINEAR)
        cv2.add(c.img, up, dst=c.img)

    def draw(self, img, now, mask=None, top=0):
        h, w = img.shape[:2]
        s = max(0.5, w / 1280)
        if any(v > 0 for v in self.lv.values()):
            self._grade(img)
            w2 = min(w, LEBAR_KERJA)
            h2 = max(2, int(round(h * w2 / w)))
            alpha = self._alpha(mask, w2, h2)
            c = SimpleNamespace(img=img, w=w, h=h, w2=w2, h2=h2, k=w2 / w, now=now, dt=self.dt, alpha=alpha,
                                body=alpha > 0.5, bg=np.zeros((h2, w2, 3), np.uint8), fg=np.zeros((h2, w2, 3), np.uint8),
                                bgf=None, flash_bg=np.zeros(3, np.float32), add_all=np.zeros(3, np.float32),
                                shake=0.0, crisp=[], arcs=[])

            def add_bg(arr):
                """Tambah cahaya halus (awan, asap, api) ke latar; boleh dihitung di resolusi lebih kecil."""
                if arr.shape[:2] != (h2, w2):
                    arr = cv2.resize(arr, (w2, h2), interpolation=cv2.INTER_LINEAR)
                if c.bgf is None:
                    c.bgf = arr.astype(np.float32, copy=True)
                else:
                    c.bgf += arr
            c.add_bg = add_bg
            lv, mx, A, an = self.lv, self.mx, self.active, self.anchor
            if lv["disko"] > 0:
                self.disko.render(c, lv["disko"], mx["disko"], A == "disko", an.get("disko"), self.beat_time())
            if lv["aura"] > 0:
                self.aura.render(c, lv["aura"], mx["aura"], A == "aura", min(1.0, self.charge / AURA_MAX), an.get("aura"), self.play)
            if lv["badai"] > 0:
                self.badai.render(c, lv["badai"], mx["badai"], A == "badai", an.get("badai"), self.play)
            if lv["cinta"] > 0:
                self.cinta.render(c, lv["cinta"], mx["cinta"], A == "cinta", an.get("cinta"), self.heart, self.play)
            if lv["listrik"] > 0:
                self.listrik.render(c, lv["listrik"], mx["listrik"], A == "listrik", an.get("listrik"), self.play)
            if np.any(c.add_all > 0.5):
                cv2.add(img, (float(c.add_all[0]), float(c.add_all[1]), float(c.add_all[2]), 0.0), dst=img)
            self._compose(c)
            if lv["cinta"] > 0:
                self.cinta.draw_sprites(img, now, lv["cinta"], mx["cinta"], self.heart)
            for pts, col, th, op in c.crisp:  # garis inti tajam; saat memudar cukup pendarnya (jangan jadi garis gelap)
                if op > 0.6:
                    cv2.polylines(img, [pts], False, col, th, cv2.LINE_AA)
            for (px, py), r, ck in c.arcs:  # lingkar isi daya aura
                cv2.ellipse(img, (int(px), int(py)), (int(r), int(r)), -90, 0, 360 * ck, (60, 200, 255), max(2, int(3 * s)), cv2.LINE_AA)
            self.shake = max(self.shake * math.exp(-self.dt * 6), c.shake)
            if GUNCANG and self.shake > 0.02:
                a = self.shake
                tx, ty = self.rng.normal(0, h * 0.012 * a, 2)
                z = 1 + 0.03 * a
                M = np.array([[z, 0, (1 - z) * w / 2 + tx], [0, z, (1 - z) * h / 2 + ty]], np.float32)
                img[:] = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        if LABEL_TANGAN:
            self._labels(img, s)
        self._banner(img, now, s, top)

    def _labels(self, img, s):
        h, w = img.shape[:2]
        placed = []  # kotak label yang sudah digambar, supaya label dua tangan tidak bertumpuk
        for p, lab, up, g in sorted(self.info, key=lambda x: x[0][0][0]):
            hs = hsize(p)
            for a, b in jari.KERANGKA:
                cv2.line(img, (int(p[a][0]), int(p[a][1])), (int(p[b][0]), int(p[b][1])), (245, 245, 245), max(2, int(2 * s)), cv2.LINE_AA)
            for q in p:
                cv2.circle(img, (int(q[0]), int(q[1])), max(3, int(4 * s)), (40, 40, 235), -1, cv2.LINE_AA)
            side = {"Left": "Kiri", "Right": "Kanan"}.get(lab, "Tangan")
            line1 = f"{side}: {sum(up)} jari" + (f" | {NAMA_GESTUR[g]}" if g else "")
            names = [n for n, u in zip(NAMA_JARI, up) if u]
            line2 = ", ".join(names) if names else "Kepal"
            px1, px2 = int(30 * s), int(21 * s)
            s1 = self.teks.sprite(line1, px1, (70, 255, 90))
            s2 = self.teks.sprite(line2, px2, (255, 205, 120))
            bw = max(s1[1].shape[1], s2[1].shape[1]) if s1 and s2 else int(330 * s)
            bh = int(62 * s)
            x = min(max(int(p[0][0]) - bw // 2, 8), max(8, w - bw - 8))
            y = min(int(p[0][1] + 0.35 * hs), h - bh - 8)
            for _ in range(4):
                hit = [r for r in placed if x < r[2] and r[0] < x + bw and y < r[3] and r[1] < y + bh]
                if not hit:
                    break
                y = max(hit, key=lambda r: r[3])[3] + 4  # geser ke bawah label yang ditabrak
                if y + bh > h:
                    y = min(r[1] for r in hit) - bh - 4
            placed.append((x, y, x + bw, y + bh))
            self.teks.draw(img, line1, x, y, px1, (70, 255, 90))
            self.teks.draw(img, line2, x, y + int(36 * s), px2, (255, 205, 120))

    def _banner(self, img, now, s, top):
        if self.banner is None:
            return
        text, col, t0 = self.banner
        age = now - t0
        if age > 1.8:
            self.banner = None
            return
        pop = min(1.0, age / 0.2)
        scale = 1.25 - 0.25 * pop
        op = 1.0 if age < 1.4 else max(0.0, 1 - (age - 1.4) / 0.4)
        px = int(round(64 * s * scale / 4) * 4)
        self.teks.draw(img, text, img.shape[1] / 2, top + 75 * s, px, (255, 255, 255), "judul", col, op, center=True)
