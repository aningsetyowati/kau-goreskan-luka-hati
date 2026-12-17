"""Retrolens - mode LUKA HATI.

LOVE (finger heart)   = hati merah utuh berdenyut muncul di atas jarimu
LOVE lalu KEPALKAN    = hati RETAK, terbelah dua, serpihan jatuh + kaca pecah
TELUNJUK ATAS         = menggores layar: goresan cakar merah, meneteskan darah
Suasana: layar jadi dingin & gelap, kelopak merah jatuh di BELAKANG badan (butuh segmentasi), musik piano sedih.
Semua suara dibuat dengan numpy (tanpa file audio) dan diputar lewat sounddevice (opsional)."""
import math
import threading

import cv2
import numpy as np

import jari
from jari import d

# ===================== PENGATURAN =====================
LABEL_TANGAN = True   # kerangka tangan + nama gestur
TAHAN = 0.25          # detik gestur love harus ditahan sebelum hati muncul
HATI_TAHAN = 1.2      # detik hati tetap ada setelah love dilepas (waktu untuk mengepal)
LEBAR_KERJA = 640     # lebar lapisan goresan/kelopak (kecilkan kalau berat)
GUNCANG = True        # layar berguncang saat hati retak
VOLUME = 0.7          # 0 - 1
BPM = 72              # tempo musik sedih
SP = 256              # ukuran sprite hati
# ======================================================

SR = 44100
NAMA_GESTUR = {"love": "Love", "tunjuk": "Telunjuk", "kepal": "Kepal"}


def hsize(p):
    return max(1.0, d(p[0], p[9]))


def classify(p, up):
    """'love' | 'tunjuk' | 'kepal' | None"""
    s = hsize(p)
    fold = [not u for u in up[1:]]
    if (fold[1] and fold[2] and fold[3] and min(d(p[4], p[8]), d(p[4], p[7])) < 0.4 * s
            and d(p[8], p[0]) > 1.1 * s and d(p[4], p[0]) > 1.1 * s):
        return "love"
    if up[1] and not (up[2] or up[3] or up[4]):
        return "tunjuk"
    if not any(up[1:]) and max(d(p[t], p[0]) for t in (8, 12, 16, 20)) < 1.25 * s:
        return "kepal"
    return None


# ---------------------------------------------------------------------
# Sprite & gambar
# ---------------------------------------------------------------------

def _heart_pts(N):
    t = np.linspace(0, 2 * np.pi, 600)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    sc = 0.9 * N / max(np.ptp(x), np.ptp(y))
    return np.stack([(x - (x.max() + x.min()) / 2) * sc + N / 2, (y - (y.max() + y.min()) / 2) * sc + N / 2], 1)


def make_heart(rng):
    """-> (utuh, kiri, kanan, pivot_kiri, pivot_kanan); tiap sprite float32 (SP,SP,4) = warna premultiplied + alpha."""
    S, N = SP, SP * 3
    pts = _heart_pts(N)
    m = np.zeros((N, N), np.uint8)
    cv2.fillPoly(m, [pts.astype(np.int32)], 255, cv2.LINE_AA)
    A = cv2.resize(m, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    dome = cv2.GaussianBlur(A, (0, 0), S * 0.1)
    yy = np.linspace(0, 1, S, dtype=np.float32)[:, None]
    shade = (0.45 + 0.8 * dome) * (1.1 - 0.3 * yy)
    rgb = np.array((45, 35, 225), np.float32)[None, None, :] * shade[:, :, None]
    edge = A - cv2.erode(A, np.ones((3, 3), np.uint8), iterations=max(1, S // 50))
    rgb *= (1 - 0.45 * edge)[:, :, None]
    hl = np.zeros((S, S), np.float32)
    cv2.ellipse(hl, (int(0.31 * S), int(0.3 * S)), (int(0.11 * S), int(0.06 * S)), -35, 0, 360, 1.0, -1, cv2.LINE_AA)
    hl = cv2.GaussianBlur(hl, (0, 0), S * 0.015) * 0.8
    rgb = rgb * (1 - hl[:, :, None]) + 255 * hl[:, :, None]
    rgb = np.clip(rgb, 0, 255)

    def pack(al):
        return np.dstack([rgb * al[:, :, None], al]).astype(np.float32)

    # garis retak zig-zag dari lekuk atas sampai ujung bawah
    top = pts[0] * S / N
    bot = pts[int(np.argmax(pts[:, 1]))] * S / N
    ys = np.linspace(top[1], bot[1], 9)
    xs = S / 2 + rng.normal(0, 0.055 * S, 9)
    xs[0], xs[-1] = top[0], bot[0]
    zz = [(float(x), float(y)) for x, y in zip(xs, ys)]
    poly = np.array([(-5, -5), (top[0], -5)] + zz + [(bot[0], S + 5), (-5, S + 5)], np.float32)
    ml = np.zeros((S * 3, S * 3), np.uint8)
    cv2.fillPoly(ml, [(poly * 3).astype(np.int32)], 255, cv2.LINE_AA)
    ml = cv2.resize(ml, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    AL, AR = A * ml, A * (1 - ml)
    # tepi retakan digelapkan
    crack = np.zeros((S, S), np.uint8)
    cv2.polylines(crack, [np.array(zz, np.int32)], False, 255, max(2, S // 40), cv2.LINE_AA)
    dark = 1 - 0.7 * cv2.GaussianBlur(crack.astype(np.float32) / 255, (0, 0), 1.5)
    xx, yy2 = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))

    def piv(al):
        t = max(1e-6, float(al.sum()))
        return float((al * xx).sum() / t), float((al * yy2).sum() / t)

    def pack2(al):
        st = pack(al)
        st[:, :, :3] *= dark[:, :, None]
        return st

    return pack(A), pack2(AL), pack2(AR), piv(AL), piv(AR)


def paste(img, st, piv, dst, scale, ang, op=1.0):
    """Tempel sprite (S,S,4) diputar `ang` derajat di titik `piv` dan diskalakan; titik piv jatuh di `dst`."""
    S = st.shape[0]
    D = int(S * scale * 2.0) + 4
    R = cv2.getRotationMatrix2D((float(piv[0]), float(piv[1])), float(ang), float(scale))
    R[0, 2] += D / 2 - piv[0]
    R[1, 2] += D / 2 - piv[1]
    patch = cv2.warpAffine(st, R, (D, D), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    H, W = img.shape[:2]
    x0, y0 = int(round(dst[0] - D / 2)), int(round(dst[1] - D / 2))
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + D), min(H, y0 + D)
    if xb <= xa or yb <= ya:
        return
    pt = patch[ya - y0:yb - y0, xa - x0:xb - x0]
    a = pt[:, :, 3:4] * op
    roi = img[ya:yb, xa:xb]
    roi[:] = np.clip(roi.astype(np.float32) * (1 - a) + pt[:, :, :3] * op, 0, 255).astype(np.uint8)


_rr = np.hypot(*np.meshgrid(np.linspace(-1, 1, 128), np.linspace(-1, 1, 128))).astype(np.float32)
GLOW = (np.exp(-(_rr * 2.4) ** 2) * (_rr <= 1)).astype(np.float32)


def add_glow(img, cx, cy, rad, col, amp):
    rad = int(rad)
    if rad < 2 or amp <= 0:
        return
    D = 2 * rad
    H, W = img.shape[:2]
    x0, y0 = int(cx - rad), int(cy - rad)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + D), min(H, y0 + D)
    if xb <= xa or yb <= ya:
        return
    g = cv2.resize(GLOW, (D, D), interpolation=cv2.INTER_LINEAR)[ya - y0:yb - y0, xa - x0:xb - x0, None]
    roi = img[ya:yb, xa:xb]
    roi[:] = np.clip(roi + g * (np.array(col, np.float32) * amp), 0, 255).astype(np.uint8)


def teks(img, text, cx, cy, scale, col, op=1.0, thick=2):
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    org = (int(cx - tw / 2), int(cy + th / 2))
    ov = img.copy() if op < 0.99 else img
    cv2.putText(ov, text, org, font, scale, (0, 0, 0), thick + 5, cv2.LINE_AA)
    cv2.putText(ov, text, org, font, scale, col, thick, cv2.LINE_AA)
    if ov is not img:
        cv2.addWeighted(ov, op, img, 1 - op, 0, dst=img)


# ---------------------------------------------------------------------
# Suara (numpy)
# ---------------------------------------------------------------------

def _t(n):
    return np.arange(n, dtype=np.float32) / SR


def _filt(x, lo=None, hi=None, order=2):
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
    n = len(buf)
    i = start % n
    k = min(len(sig), n - i)
    buf[i:i + k] += sig[:k]
    rest = sig[k:]
    while len(rest):
        k = min(len(rest), n)
        buf[:k] += rest[:k]
        rest = rest[k:]


def _nada(f, dur):
    n = int(dur * SR)
    t = _t(n)
    y = np.zeros(n, np.float32)
    for k in range(1, 6):
        if f * k < SR / 2.2:
            y += np.sin(2 * np.pi * f * k * t) / k ** 1.2 * np.exp(-t * (2.2 + 1.6 * k))
    return y * (1 - np.exp(-t * 400))


def buat_suara(rng):
    S = {}
    step = round(60 / BPM / 2 * SR)
    mix = np.zeros(step * 32, np.float32)
    akor = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (261.63, 329.63, 392.0), (196.0, 246.94, 293.66)]
    bass = [110.0, 87.31, 130.81, 98.0]
    pola = [0, 1, 2, 1, 2, 1, 2, 1]
    for bar in range(4):
        for i in range(8):
            f = akor[bar][pola[i]] * (2 if i >= 4 else 1)
            _place(mix, _nada(f, 1.6) * 0.22, (bar * 8 + i) * step)
        _place(mix, _nada(bass[bar], 3.0) * 0.35, bar * 8 * step)
    for dly, g in ((0.23, 0.35), (0.37, 0.25)):  # gema sederhana (melingkar -> loop tetap mulus)
        mix = mix + np.roll(mix, int(dly * SR)) * g
    S["sedih"] = _norm(mix, 0.6)
    # kaca retak: klik-klik tajam + dentum rendah
    n = int(SR * 0.9)
    t = _t(n)
    y = _filt(rng.uniform(-1, 1, n).astype(np.float32), 3000) * np.exp(-t * 25)
    for dl in (0.03, 0.07, 0.12, 0.2, 0.28):
        k = int(dl * SR)
        tt = _t(n - k)
        y[k:] += _filt(rng.uniform(-1, 1, n - k).astype(np.float32), 2500) * np.exp(-tt * 60) * 0.7
    y += 0.9 * np.sin(2 * np.pi * 55 * t) * np.exp(-t * 12)
    S["retak"] = _norm(y, 0.95)
    # serpihan kaca berdenting
    n = int(SR * 1.4)
    t = _t(n)
    y = np.zeros(n, np.float32)
    for _ in range(14):
        k = int(rng.uniform(0, 0.6) * SR)
        f = rng.uniform(2000, 6000)
        tt = _t(n - k)
        y[k:] += np.sin(2 * np.pi * f * tt) * np.exp(-tt * rng.uniform(8, 25)) * rng.uniform(0.2, 0.6)
    S["pecah"] = _norm(y, 0.5)
    # goresan
    n = int(SR * 0.5)
    t = _t(n)
    S["gores"] = _norm(_filt(rng.uniform(-1, 1, n).astype(np.float32), 500, 6000) * np.sin(np.pi * t / 0.5) ** 2, 0.5)
    # denyut jantung
    n = int(SR * 0.6)
    t = _t(n)
    y = np.sin(2 * np.pi * 60 * t) * np.exp(-t * 18)
    k = int(0.22 * SR)
    y[k:] += 0.7 * np.sin(2 * np.pi * 55 * t[:n - k]) * np.exp(-t[:n - k] * 18)
    S["denyut"] = _norm(y, 0.8)
    return S


class Mixer:
    """1 loop (piano sedih, volume naik-turun halus) + suara sekali bunyi, lewat satu stream sounddevice."""

    def __init__(self):
        self.ok = False
        self.lock = threading.Lock()
        self.loop, self.shots, self.voices = None, {}, []
        self.pos, self.gain, self.target, self.master = 0, 0.0, 0.0, VOLUME
        self.stream = None
        try:
            import sounddevice as sd
            self.stream = sd.OutputStream(samplerate=SR, channels=1, dtype="float32", blocksize=512, callback=self._cb)
            self.stream.start()
            self.ok = True
            threading.Thread(target=self._build, daemon=True).start()
        except Exception as e:
            print("Suara mode LUKA tidak tersedia:", e)

    def _build(self):
        s = buat_suara(np.random.default_rng(7))
        loop = s.pop("sedih")
        with self.lock:
            self.loop, self.shots = loop, s

    def play(self, name, gain=1.0):
        s = self.shots.get(name)
        if not self.ok or s is None or self.master <= 0:
            return
        with self.lock:
            self.voices = (self.voices + [[s, 0, gain]])[-16:]

    def _cb(self, outdata, frames, time_info, status):
        out = np.zeros(frames, np.float32)
        with self.lock:
            if self.loop is not None:
                g0, g1 = self.gain, self.target
                if g0 < 1e-4 and g1 < 1e-4:
                    self.gain, self.pos = 0.0, 0
                else:
                    ge = g0 + (g1 - g0) * min(1.0, frames / (SR * 0.5))
                    idx = (self.pos + np.arange(frames)) % len(self.loop)
                    out += self.loop[idx] * np.linspace(g0, ge, frames, dtype=np.float32)
                    self.pos = (self.pos + frames) % len(self.loop)
                    self.gain = ge
            keep = []
            for v in self.voices:
                s, pos, g = v
                k = min(frames, len(s) - pos)
                if k > 0:
                    out[:k] += s[pos:pos + k] * g
                v[1] = pos + max(k, 0)
                if v[1] < len(s):
                    keep.append(v)
            self.voices = keep
        outdata[:, 0] = np.tanh(out * self.master)

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None


# ---------------------------------------------------------------------
# Efek utama
# ---------------------------------------------------------------------

class Luka:
    def __init__(self, sound_on=lambda: True):
        self.sound_on = sound_on
        self.rng = np.random.default_rng()
        self.mixer = None
        self.sp = None
        self.size = None
        self.grade = self.gkey = None
        self.reset()

    # --- siklus hidup ---
    def reset(self):
        self.info = []
        self.love_t = None
        self.love_seen = -99.0
        self.cool = 0.0
        self.fist_t = None
        self.hv = 0.0
        self.hx = self.hy = 0.0
        self.hsz = 200.0
        self.pieces, self.shards, self.drips, self.petals = [], [], [], []
        self.sc_t = self.sc_prev = None
        self.sc_prev_t = -9.0
        self.last_gores = self.last_banner = -9.0
        self.mood = 0.0
        self.flash = self.shake = 0.0
        self.banner = None
        self.dt = 0.0
        self.was_alive = False
        self.cut = None

    def enter(self):
        if self.mixer is None:
            self.mixer = Mixer()

    def leave(self):
        self.reset()
        if self.mixer is not None:
            self.mixer.target = 0.0

    def close(self):
        if self.mixer is not None:
            self.mixer.close()

    def play(self, name, gain=1.0):
        if self.mixer is not None and self.sound_on():
            self.mixer.play(name, gain)

    def paksa_retak(self, now, w, h):
        """Dipanggil dari keyboard (spasi): munculkan hati lalu pecahkan."""
        self.hx, self.hy, self.hsz = w / 2, h * 0.42, 0.3 * h
        self.hv = 1.0
        self._pecah(now, w, h)

    def _ensure(self, w, h):
        if self.size != (w, h):
            w2 = min(w, LEBAR_KERJA)
            self.k = w2 / w
            self.w2, self.h2 = w2, max(2, int(round(h * w2 / w)))
            self.cut = np.zeros((self.h2, self.w2), np.float32)
            self.petals.clear()
            self.drips.clear()
            self.size = (w, h)
        if self.sp is None:
            self.sp = make_heart(self.rng)

    # --- logika ---
    def update(self, hands, labels, now, dt, w, h):
        self.dt = min(max(dt, 0.0), 0.1)
        self._ensure(w, h)
        dt = self.dt
        S = h / 720
        self.info = []
        for p, lab in zip(hands, labels):
            up = jari.fingers_up(p)
            self.info.append((p, lab, up, classify(p, up)))
        self.tmp = np.zeros((self.h2, self.w2), np.uint8)

        # --- hati utuh ---
        loves = [p for p, _l, _u, g in self.info if g == "love"]
        if loves:
            if self.love_t is None:
                self.love_t = now
            p = loves[0]
            if now - self.love_t >= TAHAN and now >= self.cool:
                self.love_seen = now
                hs = hsize(p)
                tx, ty = (p[4][0] + p[8][0]) / 2, (p[4][1] + p[8][1]) / 2
                size = float(np.clip(2.2 * hs, 0.12 * h, 0.4 * h))
                tgt = (tx, ty - 0.55 * size)
                if self.hv < 0.05:
                    self.hx, self.hy, self.hsz = tgt[0], tgt[1], size
                else:
                    self.hx += (tgt[0] - self.hx) * 0.4
                    self.hy += (tgt[1] - self.hy) * 0.4
                    self.hsz += (size - self.hsz) * 0.3
        else:
            self.love_t = None
        alive = now - self.love_seen < HATI_TAHAN and now >= self.cool
        self.hv += ((1.0 if alive else 0.0) - self.hv) * min(1.0, dt * 8)
        if self.hv < 0.02 and not alive:
            self.hv = 0.0
        if alive and not self.was_alive:
            self.play("denyut", 0.8)
            self.banner = ("HATI UTUH", now, (120, 110, 255))
        self.was_alive = alive

        # --- kepal => retak ---
        if any(g == "kepal" for *_x, g in self.info):
            if self.fist_t is None:
                self.fist_t = now
            if now - self.fist_t >= 0.1 and alive and self.hv > 0.5:
                self._pecah(now, w, h)
        else:
            self.fist_t = None

        # --- goresan ---
        tp = [x for x in self.info if x[3] == "tunjuk"]
        scratching = False
        if tp:
            tip = tp[0][0][8]
            if self.sc_t is None:
                self.sc_t = now
            if now - self.sc_t >= 0.12:
                scratching = True
                new = tip
                if self.sc_prev is not None and now - self.sc_prev_t < 0.2:
                    new = (self.sc_prev[0] * 0.5 + tip[0] * 0.5, self.sc_prev[1] * 0.5 + tip[1] * 0.5)
                    L = d(self.sc_prev, new)
                    if 0.004 * h < L < 0.5 * h:
                        self._segmen(self.sc_prev, new, h)
                        if self.rng.random() < 0.1:
                            self.drips.append([new[0], new[1], self.rng.uniform(40, 120) * S,
                                               self.rng.uniform(0.05, 0.25) * h])
                if (self.sc_prev is None or now - self.sc_prev_t > 0.5) and now - self.last_gores > 0.8:
                    self.play("gores", 0.8)
                    self.last_gores = now
                if now - self.last_banner > 3.0:
                    self.banner = ("GORESAN LUKA", now, (60, 60, 255))
                    self.last_banner = now
                self.sc_prev, self.sc_prev_t = new, now
        else:
            self.sc_t = None

        # --- tetesan darah ---
        keep = []
        for dr in self.drips:
            y1 = dr[1] + dr[2] * dt
            cv2.line(self.tmp, (int(dr[0] * self.k), int(dr[1] * self.k)), (int(dr[0] * self.k), int(y1 * self.k)),
                     255, 2, cv2.LINE_AA)
            cv2.circle(self.tmp, (int(dr[0] * self.k), int(y1 * self.k)), 2, 255, -1, cv2.LINE_AA)
            dr[1], dr[3] = y1, dr[3] - dr[2] * dt
            dr[2] *= 0.995
            if dr[3] > 0 and y1 < h:
                keep.append(dr)
        self.drips = keep
        self.cut *= math.exp(-dt * 0.25)
        np.maximum(self.cut, self.tmp.astype(np.float32) / 255, out=self.cut)
        self.cut[self.cut < 0.01] = 0

        # --- pecahan bergerak ---
        keep = []
        for pc in self.pieces:
            pc["vy"] += 1600 * S * dt
            pc["x"] += pc["vx"] * dt
            pc["y"] += pc["vy"] * dt
            pc["ang"] += pc["vang"] * dt
            if pc["y"] < h + pc["size"] and now - pc["t0"] < 4:
                keep.append(pc)
        self.pieces = keep
        keep = []
        for sh in self.shards:
            sh[3] += 1400 * S * dt
            sh[0] += sh[2] * dt
            sh[1] += sh[3] * dt
            sh[4] += sh[5] * dt
            if sh[1] < h + 40:
                keep.append(sh)
        self.shards = keep

        # --- suasana ---
        sedih = alive or scratching or bool(self.pieces) or bool(self.shards) or float(self.cut.max()) > 0.04
        self.mood += ((1.0 if sedih else 0.0) - self.mood) * min(1.0, dt * (2.0 if sedih else 0.8))
        if self.mood < 0.01 and not sedih:
            self.mood = 0.0
        if self.mixer is not None:
            self.mixer.master = VOLUME if self.sound_on() else 0.0
            self.mixer.target = 0.55 * self.mood

    def _segmen(self, a, b, h):
        """Goresan cakar: 3 garis sejajar yang bergetar."""
        k, rng = self.k, self.rng
        L = d(a, b)
        nx, ny = -(b[1] - a[1]) / L, (b[0] - a[0]) / L
        n = max(2, int(L * k / 6))
        for off, th in ((0, 3), (-1, 2), (1, 2)):
            o = off * 0.016 * h
            pts = []
            for i in range(n + 1):
                t = i / n
                j = rng.normal(0, 0.0025 * h)
                pts.append((int((a[0] + (b[0] - a[0]) * t + nx * (o + j)) * k),
                            int((a[1] + (b[1] - a[1]) * t + ny * (o + j)) * k)))
            cv2.polylines(self.tmp, [np.array(pts, np.int32)], False, 255, th, cv2.LINE_AA)

    def _pecah(self, now, w, h):
        S, rng = h / 720, self.rng
        scale = self.hsz / (SP * 0.9)
        _full, L, R, pl, pr = self.sp
        for side, st, pv in ((-1, L, pl), (1, R, pr)):
            self.pieces.append({
                "sp": st, "piv": pv, "scale": scale, "size": self.hsz, "t0": now,
                "x": self.hx + (pv[0] - SP / 2) * scale, "y": self.hy + (pv[1] - SP / 2) * scale,
                "vx": side * rng.uniform(90, 200) * S, "vy": -rng.uniform(120, 260) * S,
                "ang": 0.0, "vang": side * rng.uniform(30, 90)})
        for _ in range(22):
            a = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(0, 0.3) * self.hsz
            sp = rng.uniform(80, 420) * S
            self.shards.append([self.hx + r * math.cos(a), self.hy + r * math.sin(a) * 0.6,
                                math.cos(a) * sp, math.sin(a) * sp - 200 * S, rng.uniform(0, 6.3),
                                rng.normal(0, 6), rng.uniform(0.02, 0.06) * self.hsz * 2,
                                tuple(int(c) for c in rng.choice([(40, 30, 200), (60, 40, 235), (25, 20, 150)]))])
        self.play("retak", 1.0)
        self.play("pecah", 0.8)
        self.flash, self.shake = 1.0, 1.0
        self.banner = ("HATI RETAK", now, (60, 60, 255))
        self.hv, self.love_seen, self.cool, self.was_alive = 0.0, -99.0, now + 1.2, False
        self.fist_t = None

    # --- gambar ---
    def _grade(self, img):
        h, w = img.shape[:2]
        q = int(round(self.mood * 12))
        if (w, h, q) != self.gkey:
            gh, gw = 45, 80
            yy = np.linspace(-1, 1, gh, dtype=np.float32)[:, None]
            xx = np.linspace(-1, 1, gw, dtype=np.float32)[None, :]
            vig = np.clip(xx ** 2 * 0.7 + yy ** 2 * 0.6, 0, 1)
            m = q / 12
            tint = np.array((1.0, 0.86, 0.74), np.float32)  # BGR: dingin kebiruan
            G = (1 + (tint - 1) * m)[None, None, :] * (1 - 0.55 * m * vig)[:, :, None]
            self.grade = cv2.resize(np.clip(G * 255, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
            self.gkey = (w, h, q)
        cv2.multiply(img, self.grade, dst=img, scale=1 / 255)
        de = 0.45 * self.mood
        if de > 0.03:
            gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            cv2.addWeighted(img, 1 - de, gray, de, 0, dst=img)

    def _kelopak(self, img, alpha):
        """Kelopak merah jatuh di belakang badan."""
        rng, dt = self.rng, self.dt
        w2, h2 = self.w2, self.h2
        hs = h2 / 720
        if self.mood > 0.3:
            for _ in range(int(rng.poisson(dt * 14 * self.mood))):
                self.petals.append([rng.uniform(0, w2), -6.0, rng.normal(0, 15) * hs, rng.uniform(40, 110) * hs,
                                    rng.uniform(0, 180), rng.normal(0, 90), rng.uniform(3, 7) * hs, rng.uniform(0, 6.3)])
        bg = np.zeros((h2, w2, 3), np.uint8)
        keep = []
        for pt in self.petals:
            pt[0] += (pt[2] + math.sin(self.petals.__len__() * 0.1 + pt[7] + pt[1] * 0.02) * 30 * hs) * dt
            pt[1] += pt[3] * dt
            pt[4] += pt[5] * dt
            if pt[1] < h2 + 10:
                keep.append(pt)
                cv2.ellipse(bg, (int(pt[0]), int(pt[1])), (max(1, int(pt[6])), max(1, int(pt[6] * 0.55))), pt[4],
                            0, 360, (50, 25, 215), -1, cv2.LINE_AA)
        self.petals = keep[-300:]
        if not keep:
            return
        L = bg.astype(np.float32)
        if alpha is not None:
            a = cv2.resize(alpha, (w2, h2), interpolation=cv2.INTER_AREA)
            L *= (1 - a)[:, :, None]
        L = L + cv2.GaussianBlur(L, (0, 0), max(1.0, w2 * 0.006)) * 0.8
        up = cv2.resize(np.clip(L, 0, 255).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        cv2.add(img, up, dst=img)

    def _luka(self, img):
        cut = self.cut
        if cut is None or float(cut.max()) < 0.02:
            return
        h, w = img.shape[:2]
        a = cv2.resize((cut * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
        g = cv2.resize((cv2.GaussianBlur(cut, (0, 0), self.w2 * 0.006) * 255).clip(0, 255).astype(np.uint8), (w, h),
                       interpolation=cv2.INTER_LINEAR)
        inv = 255 - cv2.convertScaleAbs(a, alpha=0.85)
        cv2.multiply(img, cv2.merge([inv, inv, inv]), dst=img, scale=1 / 255)
        z = np.zeros_like(a)
        luka = cv2.merge([cv2.convertScaleAbs(a, alpha=45 / 255), cv2.convertScaleAbs(a, alpha=25 / 255),
                          cv2.convertScaleAbs(a, alpha=235 / 255)])
        glow = cv2.merge([z, cv2.convertScaleAbs(g, alpha=0.05), cv2.convertScaleAbs(g, alpha=0.4)])
        cv2.add(img, luka, dst=img)
        cv2.add(img, glow, dst=img)

    def draw(self, img, now, alpha=None, top=0):
        """alpha = float32 (h, w) 0..1, badan = 1 (boleh None)."""
        h, w = img.shape[:2]
        s = max(0.5, w / 1280)
        self._ensure(w, h)
        if self.mood > 0.01:
            self._grade(img)
            self._kelopak(img, alpha)
        self._luka(img)
        # hati utuh
        if self.hv > 0.02:
            p = now % 0.9
            beat = math.exp(-(p / 0.06) ** 2) + 0.6 * math.exp(-((p - 0.22) / 0.06) ** 2)
            size = self.hsz * (0.2 + 0.8 * min(1.0, self.hv * 1.3)) * (1 + 0.1 * beat)
            add_glow(img, self.hx, self.hy, size * 1.1, (60, 30, 255), 0.7 * self.hv)
            paste(img, self.sp[0], (SP / 2, SP / 2), (self.hx, self.hy), size / (SP * 0.9), 0, self.hv)
        # pecahan hati
        for pc in self.pieces:
            paste(img, pc["sp"], pc["piv"], (pc["x"], pc["y"]), pc["scale"], pc["ang"])
        for x, y, _vx, _vy, ang, _va, sz, col in self.shards:
            pts = np.array([(x + sz * math.cos(ang + i * 2.094), y + sz * math.sin(ang + i * 2.094) * 1.4)
                            for i in range(3)], np.int32)
            cv2.fillConvexPoly(img, pts, col, cv2.LINE_AA)
        # kilat merah + guncangan
        if self.flash > 0.02:
            cv2.add(img, (0, 0, int(110 * self.flash), 0), dst=img)
        self.flash *= math.exp(-self.dt * 5)
        self.shake *= math.exp(-self.dt * 6)
        if GUNCANG and self.shake > 0.02:
            a = self.shake
            tx, ty = self.rng.normal(0, h * 0.012 * a, 2)
            z = 1 + 0.03 * a
            M = np.array([[z, 0, (1 - z) * w / 2 + tx], [0, z, (1 - z) * h / 2 + ty]], np.float32)
            img[:] = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        if LABEL_TANGAN:
            self._labels(img, s)
        if self.banner is not None:
            text, t0, col = self.banner
            age = now - t0
            if age > 1.8:
                self.banner = None
            else:
                pop = min(1.0, age / 0.2)
                op = 1.0 if age < 1.4 else max(0.0, 1 - (age - 1.4) / 0.4)
                teks(img, text, w / 2, top + 75 * s, (1.25 - 0.25 * pop) * 1.9 * s, col, op, max(2, int(3 * s)))

    def _labels(self, img, s):
        for p, lab, up, g in self.info:
            for a, b in jari.KERANGKA:
                cv2.line(img, (int(p[a][0]), int(p[a][1])), (int(p[b][0]), int(p[b][1])), (235, 235, 235), max(1, int(2 * s)), cv2.LINE_AA)
            for q in p:
                cv2.circle(img, (int(q[0]), int(q[1])), max(2, int(3 * s)), (40, 40, 235), -1, cv2.LINE_AA)
            side = {"Left": "Kiri", "Right": "Kanan"}.get(lab, "Tangan")
            txt = f"{side}: {sum(up)} jari" + (f" | {NAMA_GESTUR[g]}" if g else "")
            cv2.putText(img, txt, (int(p[0][0] - 60 * s), int(p[0][1] + 40 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s,
                        (70, 255, 90), max(1, int(2 * s)), cv2.LINE_AA)
