"""Retrolens - mode KEKUATAN: kendalikan partikel energi dengan tangan, seperti punya kekuatan super.

Satu tangan MENUNJUK = kubus energi ikut ujung telunjuk. Tangan yang lain mengendalikan partikel:
kepal = partikel memadat jadi bola, buka lebar dengan cepat = MELEDAK (kekuatan berganti warna & bentuk),
kepal lalu hentakkan tangan = bola energi dilempar dan meledak."""
import math
from collections import deque

import cv2
import numpy as np

# ===================== PENGATURAN =====================
JUMLAH_PARTIKEL = 5000   # kurangi (misal 2500) kalau terasa berat
UKURAN_KUBUS = 0.2       # setengah sisi kubus, x tinggi layar
KEPAL_TAHAN = 0.3        # detik kepalan ditahan sebelum bola siap diledakkan / dilempar
LEDAK_WAKTU = 0.25       # kepalan dibuka lebar dalam waktu ini (detik) = MELEDAK. Dibuka pelan = hanya menyebar
LEMPAR_KECEPATAN = 6.0   # kepalan harus bergerak minimal ini x ukuran tangan per detik untuk melempar
LATAR_REDUP = 0.45       # terang video kamera di mode ini (1 = normal). Makin kecil makin gelap & partikel makin menyala
JEJAK = 0.8              # panjang ekor cahaya partikel, 0 (tanpa ekor) - 0.95 (sangat panjang)
GUNCANG = True           # layar berguncang saat meledak
# ======================================================

# (nama, bentuk saat padat, warna padat, warna menyebar) - warna dalam BGR
TIPE = [
    ("MATAHARI", "bola", (0, 235, 255), (40, 40, 235)),
    ("PETIR", "kulit", (255, 235, 150), (255, 120, 40)),
    ("GALAKSI", "spiral", (255, 110, 230), (255, 70, 110)),
    ("KRISTAL", "kristal", (255, 230, 140), (255, 160, 60)),
    ("PLASMA", "cincin", (90, 255, 120), (220, 50, 190)),
    ("CINTA", "hati", (160, 70, 255), (80, 30, 220)),
    ("API", "api", (60, 210, 255), (20, 70, 255)),
]

# Rusuk kubus: pasangan sudut yang berbeda tepat satu koordinat
SUDUT = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32)
# Tulang tangan MediaPipe (untuk aura yang menyelimuti tangan)
TULANG = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
          (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
RUSUK = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(SUDUT[i] != SUDUT[j]) == 1]


def _unit(rng, n):
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _tilt(p, a):
    """Miringkan bentuk (putar di sumbu x) supaya bentuk pipih tetap terlihat."""
    y, z = p[:, 1].copy(), p[:, 2].copy()
    p[:, 1], p[:, 2] = y * math.cos(a) - z * math.sin(a), y * math.sin(a) + z * math.cos(a)
    return p


def make_shape(kind, n, rng):
    """Titik-titik bentuk padat, kira-kira di dalam bola berjari-jari 1 (sumbu y ke bawah seperti layar).
    spiral & cincin dibuat datar (bidang x-z); dimiringkan ke arah kamera di Kekuatan.update."""
    if kind == "kulit":
        p = _unit(rng, n) * rng.uniform(0.85, 1.0, (n, 1))
    elif kind == "spiral":
        core = n // 5
        t = rng.random(n - core)
        ang = rng.integers(0, 3, n - core) * 2 * math.pi / 3 + t * 3 * math.pi + rng.normal(0, 0.18, n - core)
        r = 0.15 + 0.95 * t
        disk = np.stack([r * np.cos(ang), rng.normal(0, 0.05, n - core) * (1.2 - t), r * np.sin(ang)], 1)
        ball = _unit(rng, core) * rng.random((core, 1)) ** (1 / 3) * 0.28
        p = np.vstack([disk, ball])
    elif kind == "kristal":
        p = rng.normal(size=(n, 3))
        p /= np.abs(p).sum(1, keepdims=True)  # permukaan oktahedron
        p[:, 1] *= 1.35
        p *= 0.85
    elif kind == "cincin":
        u, v = rng.random(n) * 2 * math.pi, rng.random(n) * 2 * math.pi
        rr = 0.25 * np.sqrt(rng.random(n))
        p = np.stack([(0.72 + rr * np.cos(v)) * np.cos(u), rr * np.sin(v), (0.72 + rr * np.cos(v)) * np.sin(u)], 1)
    elif kind == "hati":
        t, f = rng.random(n) * 2 * math.pi, np.sqrt(rng.random(n))
        x = 16 * np.sin(t) ** 3 / 17 * f
        y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)) / 17 * f + 0.15
        p = np.stack([x, y, rng.normal(0, 0.18, n) * (1 - 0.5 * f)], 1)
    elif kind == "api":
        p = _unit(rng, n) * rng.random((n, 1)) ** (1 / 3)
        up = p[:, 1] < 0  # bagian atas meruncing seperti nyala api
        p[up, 0] *= 1 + p[up, 1] * 0.8
        p[up, 2] *= 1 + p[up, 1] * 0.8
        p[up, 1] *= 1.7
        p[:, 1] += 0.3
    else:  # bola
        p = _unit(rng, n) * rng.random((n, 1)) ** (1 / 3)
    return p.astype(np.float32)


def rotation(yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    return _mul(rx, ry)


def _mul(a, b):
    """a @ b tanpa peringatan palsu 'divide by zero in matmul' dari numpy + Accelerate di macOS."""
    with np.errstate(all="ignore"):
        return a @ b


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_info(p):
    """Bentuk tangan: menunjuk (telunjuk lurus, jari lain ditekuk), kepal, dan seberapa terbuka (0-1)."""
    s = max(1.0, _dist(p[0], p[9]))
    r = [_dist(p[t], p[0]) / s for t in (8, 12, 16, 20)]
    palm = (sum(p[i][0] for i in (0, 5, 9, 13, 17)) / 5, sum(p[i][1] for i in (0, 5, 9, 13, 17)) / 5)
    return dict(s=s, palm=palm, pointer=r[0] > 1.45 and max(r[1:]) < 1.3, fist=max(r) < 1.25,
                open=float(np.clip((sum(r) / 4 - 1.1) / 0.6, 0, 1)))


def text(img, msg, org, scale, color, thick=2):
    cv2.putText(img, msg, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, msg, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class Kekuatan:
    def __init__(self, play, say):
        self.play, self.say = play, say
        self.rng = np.random.default_rng()
        n = JUMLAH_PARTIKEL
        self.ti = 0
        self.shape = make_shape(TIPE[0][1], n, self.rng)
        self.cloud = self.rng.uniform(-1, 1, (n, 3)).astype(np.float32)
        self.phase = (self.rng.random((n, 3)) * 2 * math.pi).astype(np.float32)
        self.bright = self.rng.uniform(0.55, 1.0, n).astype(np.float32)
        self.spark = self.rng.random(n) < 0.15  # partikel percikan (API: naik ke atas)
        self.R = None
        self.P = self.V = None   # posisi & kecepatan partikel relatif terhadap jangkar (piksel)
        self.center = self.anchor = None  # pusat kubus, dan jangkar partikel (pusat kubus / bola terbang)
        self.yaw, self.pitch, self.spin = 0.4, 0.35, 0.0
        self.open = 0.75         # 0 = kepal (padat), 1 = terbuka lebar (menyebar)
        self.state, self.state_t = "kubus", 0.0  # kubus / terbang / meledak / pulang
        self.ball_v = np.zeros(2, np.float32)
        self.ret_from = None
        self.burst_t = -9.0
        self.rings = []          # gelombang: (x, y, waktu, warna, besar?). Besar = ledakan, kecil = riak bola terbang
        self.ptr_key, self.ptr_seen, self.ctrl_key = None, 0.0, None
        self.fist_seen = {}
        self.fist_since = self.release_t = None
        self.charge_played = False
        self.hist = deque(maxlen=10)
        self.ctrl = None         # (telapak, ukuran tangan) tangan pengendali, untuk indikator isi daya
        self.ctrl_pts = None     # 21 titik tangan pengendali
        self.charge_k = 0.0      # 0-1 seberapa penuh isi daya kepalan (untuk aura)
        self.dt = 1 / 30
        self.dim = LATAR_REDUP   # terang latar saat ini (meredup saat isi daya / bola terbang)
        self.shake_t = -9.0
        self.wake_t = 0.0
        self.trail = None        # lapisan cahaya setengah resolusi yang memudar pelan = ekor partikel
        self.vig = self.grid = None
        self.debris = np.zeros((0, 9), np.float32)  # serpihan ledakan: x, y, vx, vy, lahir, umur, b, g, r
        self.inflow = np.zeros((0, 3), np.float32)  # energi tersedot ke kepalan: sudut, lahir, jarak awal

    # ---------- aksi ----------
    def explode(self, at, now):
        d = self.P / np.maximum(np.linalg.norm(self.P, axis=1, keepdims=True), 1e-3)
        self.V += d * self.rng.uniform(0.8, 2.2, (len(self.P), 1)).astype(np.float32) * self.R * 5
        self.burst_t = now
        self.ti = (self.ti + 1) % len(TIPE)
        name, kind, col, _ = TIPE[self.ti]
        self.shape = make_shape(kind, len(self.P), self.rng)
        x, y = float(at[0]), float(at[1])
        self.rings += [(x, y, now, col, True), (x, y, now + 0.1, (255, 255, 255), False)]
        self.shake_t = now
        # Serpihan cahaya ke segala arah, warna kekuatan baru (sebagian putih panas)
        m = 420
        ang = self.rng.uniform(0, 2 * math.pi, m)
        sp = self.R * self.rng.uniform(2.0, 11.0, m)
        cols = np.array([col, TIPE[self.ti][3], (255, 255, 255)], np.float32)[self.rng.choice(3, m, p=[0.45, 0.35, 0.2])]
        d = np.column_stack([np.full(m, x), np.full(m, y), np.cos(ang) * sp, np.sin(ang) * sp,
                             np.full(m, now), self.rng.uniform(0.4, 1.1, m), cols]).astype(np.float32)
        self.debris = np.vstack([self.debris, d])
        self.play("ledak")
        self.say(f"MELEDAK! Kekuatan baru: {name}", 1.8)

    def throw(self, v, now):
        speed = float(np.linalg.norm(v))
        self.ball_v = (v / speed * np.clip(speed * 1.3, 6 * self.R, 16 * self.R)).astype(np.float32)
        self.state, self.state_t = "terbang", now
        self.fist_since = self.release_t = None
        self.play("lempar")

    # ---------- per frame ----------
    def update(self, hands, labels, now, dt, w, h, top=0):
        """top = batas bawah tombol di atas layar: kubus tidak naik melewatinya."""
        R = UKURAN_KUBUS * h
        if self.P is None or self.R != R:
            self.R = R
            self.center = np.array([0.3 * w, 0.55 * h], np.float32)
            self.anchor = self.center.copy()
            self.P = self.cloud * R * 0.9
            self.V = np.zeros_like(self.P)
        dt = min(max(dt, 1 / 120), 0.05)

        # Tangan kiri/kanan: label MediaPipe, atau posisi di layar kalau label kosong/kembar
        if len(set(labels)) == len(labels) and all(lab in ("Left", "Right") for lab in labels):
            keys = list(labels)
        else:
            keys = ["Right" if p[0][0] > w / 2 else "Left" for p in hands]
        info = [hand_info(p) for p in hands]
        present = dict(zip(keys, range(len(hands))))
        for k, i in present.items():
            if info[i]["fist"]:
                self.fist_seen[k] = now

        # Peran: tangan MENUNJUK menggerakkan kubus, tangan lain mengendalikan partikel.
        # Tangan yang baru saja mengepal tidak dijadikan penunjuk (saat dibuka, telunjuk sering lurus duluan).
        if self.ptr_key in present:
            if info[present[self.ptr_key]]["pointer"]:
                self.ptr_seen = now
            elif now - self.ptr_seen > 0.4:
                self.ptr_key = None
        else:
            self.ptr_key = None
        if self.ptr_key is None:
            for k, i in present.items():
                if info[i]["pointer"] and now - self.fist_seen.get(k, -9) > 0.6:
                    self.ptr_key, self.ptr_seen = k, now
                    break
        ctrl_keys = [k for k in present if k != self.ptr_key]
        ctrl_key = (self.ctrl_key if self.ctrl_key in ctrl_keys else
                    "Right" if "Right" in ctrl_keys else ctrl_keys[0] if ctrl_keys else None)
        if ctrl_key != self.ctrl_key:
            self.hist.clear()
            self.fist_since = self.release_t = None
        self.ctrl_key = ctrl_key

        if self.ptr_key is not None:
            p = hands[present[self.ptr_key]]
            d = np.array([p[8][0] - p[5][0], p[8][1] - p[5][1]], np.float32)
            d /= max(1.0, float(np.linalg.norm(d)))
            target = np.array(p[8], np.float32) + d * R * 1.25
            target[0] = np.clip(target[0], R * 0.8, w - R * 0.8)
            target[1] = np.clip(target[1], top + R * 1.1, h - R * 0.6)
            self.center += (target - self.center) * min(1.0, dt * 10)

        self.ctrl = None
        if ctrl_key is not None:
            hi = info[present[ctrl_key]]
            self.ctrl = (hi["palm"], hi["s"])
            self.ctrl_pts = hands[present[ctrl_key]]
            self.hist.append((now, hi["palm"]))
            self.open += (hi["open"] - self.open) * min(1.0, dt * 14)
            if self.state == "kubus":
                if hi["fist"]:
                    if self.fist_since is None:
                        self.fist_since, self.charge_played = now, False
                else:
                    if self.fist_since is not None and now - self.fist_since >= KEPAL_TAHAN:
                        self.release_t = now
                    self.fist_since = None
                charged = self.fist_since is not None and now - self.fist_since >= KEPAL_TAHAN
                if charged and not self.charge_played:
                    self.charge_played = True
                    self.play("padat")
                if self.release_t is not None and now - self.release_t > LEDAK_WAKTU:
                    self.release_t = None  # dibuka pelan: hanya menyebar
                if self.release_t is not None and hi["open"] > 0.7:
                    self.release_t = None
                    self.explode(self.anchor, now)
                elif charged:
                    old = next(((t, q) for t, q in self.hist if now - t <= 0.12), None)
                    if old is not None and now - old[0] > 0.03:
                        v = np.array([(hi["palm"][0] - old[1][0]), (hi["palm"][1] - old[1][1])], np.float32) / (now - old[0])
                        if float(np.linalg.norm(v)) > LEMPAR_KECEPATAN * hi["s"]:
                            self.throw(v, now)
        else:
            self.hist.clear()
            self.fist_since = self.release_t = None
            self.open += (0.75 - self.open) * min(1.0, dt * 2)  # tanpa pengendali: melayang menyebar

        # Jangkar partikel: pusat kubus, bola yang terbang, lalu pulang ke kubus
        new = self.anchor
        if self.state == "kubus":
            new = self.center.copy()
        elif self.state == "terbang":
            new = self.anchor + self.ball_v * dt
            m = R * 0.3
            if (not m < new[0] < w - m) or (not m < new[1] < h - m) or now - self.state_t > 1.2:
                new = np.clip(new, m, [w - m, h - m]).astype(np.float32)
                self.explode(new, now)
                self.state, self.state_t = "meledak", now
        elif self.state == "meledak":
            if now - self.state_t > 0.8:
                self.state, self.state_t, self.ret_from = "pulang", now, self.anchor.copy()
        elif self.state == "pulang":
            k = min(1.0, (now - self.state_t) / 0.6)
            k = k * k * (3 - 2 * k)
            new = self.ret_from + (self.center - self.ret_from) * k
            if k >= 1:
                self.state = "kubus"
        # Partikel tidak ikut melompat bersama jangkar: mereka menyusul (jadi ekor komet). Geseran di layar
        # diubah ke ruang partikel (yang nanti diputar 3D saat digambar).
        delta = np.array([new[0] - self.anchor[0], new[1] - self.anchor[1], 0], np.float32)
        self.P -= _mul(delta, rotation(self.yaw, self.pitch))
        self.anchor = np.asarray(new, np.float32)

        # Target tiap partikel: campuran bentuk padat (kepal) dan awan dalam kubus (terbuka)
        o = 0.0 if self.state == "terbang" else float(np.clip(self.open, 0, 1))
        self.yaw += dt * 0.4
        self.pitch = 0.35 + 0.1 * math.sin(now * 0.5)
        self.spin += dt * (1.0 + 2.5 * (1 - o))
        kind = TIPE[self.ti][1]
        # Bentuk padat berputar di tempat dan selalu menghadap kamera (tidak ikut putaran kubus,
        # supaya cincin/galaksi/hati tidak terlihat dari samping jadi garis tipis)
        a = 0.6 * math.sin(self.spin * 0.5) if kind == "hati" else self.spin
        c, s = math.cos(a), math.sin(a)
        S = self.shape.copy()
        S[:, 0], S[:, 2] = self.shape[:, 0] * c - self.shape[:, 2] * s, self.shape[:, 0] * s + self.shape[:, 2] * c
        if kind in ("spiral", "cincin"):
            S = _tilt(S, 1.1)
        if kind == "api":
            S[self.spark, 1] -= ((now * 0.8 + self.phase[self.spark, 0] / (2 * math.pi)) % 1.0) * 1.3
        elif kind == "kulit":
            S *= 1 + self.rng.normal(0, 0.04, (len(S), 1)).astype(np.float32)
        spread = 1.5 if self.state == "meledak" else 1.0
        cloud = (self.cloud + 0.12 * np.sin(now * 0.9 + self.phase)) * R * 0.92 * spread
        S = _mul(S, rotation(self.yaw, self.pitch))  # dari arah pandang kamera ke ruang kubus
        T = S * (R * 0.65) * (1 - o) + cloud * o

        K, damp = (150.0, 14.0) if self.state == "terbang" else (60.0, 8.0)
        age = now - self.burst_t
        if age < 0.6:  # sesaat setelah ledakan: partikel bebas terlempar dulu
            K *= 0.05 + 0.95 * (age / 0.6) ** 2
            damp *= 0.4
        self.V += ((T - self.P) * K - self.V * damp) * dt
        self.P += self.V * dt
        self.effects(now, dt)

    def effects(self, now, dt):
        """Serpihan, energi tersedot ke kepalan, riak bola terbang, dan redupnya latar."""
        self.dt = dt
        d = self.debris
        if len(d):
            d[:, 0:2] += d[:, 2:4] * dt
            d[:, 2:4] *= math.exp(-2.8 * dt)
            self.debris = d[now - d[:, 4] < d[:, 5]]

        charging = self.ctrl is not None and self.fist_since is not None and self.state == "kubus"
        self.charge_k = min(1.0, (now - self.fist_since) / KEPAL_TAHAN) if charging else 0.0
        if charging:
            m = self.rng.poisson((90 + 150 * self.charge_k) * dt)
            if m:
                new = np.column_stack([self.rng.uniform(0, 2 * math.pi, m), np.full(m, now),
                                       self.rng.uniform(1.6, 3.2, m)]).astype(np.float32)
                self.inflow = np.vstack([self.inflow, new])
            self.inflow = self.inflow[now - self.inflow[:, 1] < 0.35]
        else:
            self.inflow = self.inflow[:0]

        if self.state == "terbang" and now - self.wake_t > 0.05:
            self.wake_t = now
            self.rings.append((float(self.anchor[0]), float(self.anchor[1]), now, TIPE[self.ti][3], False))

        target = LATAR_REDUP * (0.6 if self.state == "terbang" else 1 - 0.45 * self.charge_k)
        self.dim += (target - self.dim) * min(1.0, dt * 6)

    # ---------- gambar ----------
    def _prepare(self, h, w):
        h2, w2 = (h + 1) // 2, (w + 1) // 2
        self.trail = np.zeros((h2, w2, 3), np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
        vig = np.clip(1 - 0.3 * r2, 0, 1)  # pinggir layar lebih gelap
        self.vig = cv2.merge([(vig * 255).astype(np.uint8)] * 3)
        self.grid = (xx, yy)

    def _shockwave(self, img, now):
        """Gelombang kejut membengkokkan gambar kamera di sekitarnya (seperti kaca/udara panas)."""
        h, w = img.shape[:2]
        R = self.R
        gx, gy = self.grid
        for x, y, t0, _, big in self.rings:
            k = (now - t0) / 0.6
            if not big or not 0 <= k < 1:
                continue
            r, bw, amp = R * (0.3 + 2.5 * k), R * 0.25, R * 0.22 * (1 - k)
            x0, y0 = max(0, int(x - r - 2 * bw)), max(0, int(y - r - 2 * bw))
            x1, y1 = min(w, int(x + r + 2 * bw)), min(h, int(y + r + 2 * bw))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            X, Y = gx[y0:y1, x0:x1], gy[y0:y1, x0:x1]
            dx, dy = X - x, Y - y
            rho = np.sqrt(dx * dx + dy * dy) + 1e-3
            off = amp * np.exp(-((rho - r) / bw) ** 2) / rho
            img[y0:y1, x0:x1] = cv2.remap(img, X - dx * off, Y - dy * off, cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REFLECT)

    def draw(self, img, now):
        if self.P is None:
            return
        h, w = img.shape[:2]
        if self.trail is None or self.trail.shape[:2] != ((h + 1) // 2, (w + 1) // 2):
            self._prepare(h, w)
        h2, w2 = self.trail.shape[:2]
        R = self.R
        name, kind, c_pad, c_seb = TIPE[self.ti]
        cp, cs = np.array(c_pad, np.float32), np.array(c_seb, np.float32)
        rot = rotation(self.yaw, self.pitch)
        F = 3.5 * R
        flash = max(0.0, 1 - (now - self.burst_t) / 0.25)

        # 1) Latar kamera: dibengkokkan gelombang kejut, lalu digelapkan & dipudarkan warnanya (sinematik)
        self._shockwave(img, now)
        gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        cv2.addWeighted(img, 0.55, gray, 0.45, 0, dst=img)
        dim = self.dim + (1 - self.dim) * 0.35 * flash  # kilat ledakan menerangi ruangan
        cv2.multiply(img, self.vig, dst=img, scale=dim / 255)

        # 2) Partikel (setengah resolusi): dijumlahkan, makin padat makin terang, warnanya tetap
        Q = _mul(self.P, rot.T)
        sc = F / np.maximum(F + Q[:, 2], 0.3 * F)
        sx = self.anchor[0] + Q[:, 0] * sc
        sy = self.anchor[1] + Q[:, 1] * sc
        mix = np.clip((np.linalg.norm(self.P, axis=1) - 0.5 * R) / (0.5 * R), 0, 1)[:, None]
        col = cp * (1 - mix) + cs * mix
        col *= (self.bright * np.clip(sc, 0.6, 1.4))[:, None]
        f = max(0.0, 1 - (now - self.burst_t) / 0.15)
        if f > 0:
            col = col * (1 - f) + 255 * f
        self.trail *= JEJAK ** (self.dt * 30)  # cahaya lama memudar = ekor
        hx, hy = sx * 0.5, sy * 0.5
        ok = (hx >= 0) & (hx < w2) & (hy >= 0) & (hy < h2)
        if np.any(ok):
            xi, yi, col = hx[ok].astype(np.int32), hy[ok].astype(np.int32), col[ok]
            x0, y0, x1, y1 = int(xi.min()), int(yi.min()), int(xi.max()) + 1, int(yi.max()) + 1
            rw, rh = x1 - x0, y1 - y0
            idx = (yi - y0) * rw + (xi - x0)
            cnt = np.bincount(idx, minlength=rw * rh).astype(np.float32)
            csum = np.stack([np.bincount(idx, col[:, ch], rw * rh) for ch in range(3)], 1).astype(np.float32)
            lum = 1 - np.exp(-cnt * 1.3)
            layer = (csum / np.maximum(cnt, 1)[:, None] * lum[:, None]).reshape(rh, rw, 3)
            roi = self.trail[y0:y1, x0:x1]
            np.maximum(roi, layer, out=roi)

        # 3) Efek cahaya lain (setengah resolusi, ikut berpendar)
        fx = np.zeros((h2, w2, 3), np.uint8)

        def P2(q):
            return int(q[0] * 0.5), int(q[1] * 0.5)

        def C(c, k=1.0):
            return tuple(float(v) * float(k) for v in c)

        # Inti bola: putih panas berdenyut, makin terang makin padat; jadi kepala komet saat dilempar
        core = 1.0 if self.state == "terbang" else float(np.clip((0.65 - self.open) / 0.45, 0, 1))
        if core > 0:
            pulse = 1 + 0.12 * math.sin(now * 13)
            a = P2(self.anchor)
            cv2.circle(fx, a, int(R * 0.32 * pulse), C(cp, 0.25 * core), -1, cv2.LINE_AA)
            cv2.circle(fx, a, int(R * 0.17 * pulse), C(cp, 0.6 * core), -1, cv2.LINE_AA)
            cv2.circle(fx, a, max(2, int(R * 0.07 * pulse)), C((255, 255, 255), 0.95 * core), -1, cv2.LINE_AA)

        # Aura di kepalan saat isi daya + energi tersedot masuk + sulur ke bola saat penuh
        if self.charge_k > 0 and self.ctrl is not None:
            (px, py), s = self.ctrl
            k = self.charge_k
            a = 0.35 + 0.65 * k + (0.2 * math.sin(now * 14) if k >= 1 else 0)
            # cahaya lembut mengikuti bentuk tangan (jadi pendar setelah di-blur)
            hp = [(int(q[0] * 0.5), int(q[1] * 0.5)) for q in self.ctrl_pts]
            for i, j in TULANG:
                cv2.line(fx, hp[i], hp[j], C(cp, 0.14 * a), max(2, int(s * 0.12)), cv2.LINE_AA)
            # lidah api tipis yang berkedip, keluar dari pinggir kepalan
            for i in range(28):
                th = i * 2 * math.pi / 28 + now * 1.3 + 0.4 * math.sin(now * 6 + i * 2.3)
                r0 = s * 0.6
                L = s * (0.3 + 0.5 * k) * (0.4 + 0.6 * abs(math.sin(now * 8 + i * 1.7)))
                c, sn = math.cos(th), math.sin(th)
                cv2.line(fx, (int((px + r0 * c) * 0.5), int((py + r0 * sn) * 0.5)),
                         (int((px + (r0 + L) * c) * 0.5), int((py + (r0 + L) * sn) * 0.5)),
                         C(cs if i % 3 == 0 else cp, 0.7 * a), 1, cv2.LINE_AA)
            for th, t0, r0 in self.inflow:
                e = (now - t0) / 0.35
                d0, d1 = r0 * s * (1 - e) ** 2, r0 * s * (1 - max(0.0, e - 0.15)) ** 2
                c, sn = math.cos(th), math.sin(th)
                cv2.line(fx, (int((px + d1 * c) * 0.5), int((py + d1 * sn) * 0.5)),
                         (int((px + d0 * c) * 0.5), int((py + d0 * sn) * 0.5)),
                         C(cp * (1 - e) + 255 * e, 0.5 + 0.5 * e), 1, cv2.LINE_AA)
            if k >= 1:  # sulur energi dari kepalan ke bola
                pts = []
                for t in np.linspace(0, 1, 16):
                    q = np.array([px, py]) + (self.anchor - np.array([px, py])) * t
                    nrm = np.array([-(self.anchor[1] - py), self.anchor[0] - px])
                    nrm /= max(1.0, float(np.linalg.norm(nrm)))
                    q = q + nrm * s * 0.25 * math.sin(t * math.pi) * math.sin(now * 17 + t * 9)
                    pts.append(P2(q))
                cv2.polylines(fx, [np.array(pts, np.int32)], False, C(cs, 0.9), 2, cv2.LINE_AA)

        # Petir menyambar dari inti bola saat padat
        bolts = []
        if kind == "kulit" and (self.state == "terbang" or self.open < 0.5):
            for _ in range(5):
                tgt = self.rng.integers(len(self.P))
                a = np.array(self.anchor, np.float32)
                b = np.array([sx[tgt], sy[tgt]], np.float32)
                pts = [a] + [a + (b - a) * k + (self.rng.normal(0, R * 0.06, 2) if k < 1 else 0)
                             for k in np.linspace(0, 1, 7)[1:]]
                bolts.append(np.array(pts, np.int32))
            cv2.polylines(fx, [(b // 2).astype(np.int32) for b in bolts], False, C(cs), 3, cv2.LINE_AA)

        # Gelombang kejut & riak bola terbang
        keep = []
        for ring in self.rings:
            x, y, t0, c, big = ring
            life = 0.6 if big else 0.35
            k = (now - t0) / life
            if k >= 1:
                continue
            keep.append(ring)
            if k < 0:
                continue
            if big:
                rad, th = R * (0.3 + 2.5 * k), max(1, int(9 * (1 - k)))
            else:
                rad, th = R * (0.25 + 0.6 * k), max(1, int(3 * (1 - k)))
            cv2.circle(fx, P2((x, y)), int(rad * 0.5), C(c, 1 - k * k), th, cv2.LINE_AA)
        self.rings = keep

        # Serpihan ledakan: garis cahaya yang melesat dan memudar
        for x, y, vx, vy, t0, life, b, g, r in self.debris:
            e = 1 - (now - t0) / life
            if e > 0:
                cv2.line(fx, (int((x - vx * 0.03) * 0.5), int((y - vy * 0.03) * 0.5)), (int(x * 0.5), int(y * 0.5)),
                         (float(b * e), float(g * e), float(r * e)), 1, cv2.LINE_AA)

        # 4) Pendar (bloom) dua lapis, lalu "tone map" yang menjaga warna: terang dipadatkan ke 0-255 tanpa
        #    berubah putih; hanya bagian yang sangat pekat (inti) yang memutih panas
        light = self.trail + fx.astype(np.float32)
        small = cv2.GaussianBlur(light, (0, 0), max(1.5, R * 0.025))
        q = cv2.resize(light, (w2 // 4, h2 // 4), interpolation=cv2.INTER_AREA)
        big = cv2.resize(cv2.GaussianBlur(q, (0, 0), max(2.0, R * 0.05)), (w2, h2), interpolation=cv2.INTER_LINEAR)
        light += small * 1.3 + big * 1.6
        L = light.max(axis=2) + 1e-3
        T = 255 * (1 - np.exp(-L / 170))
        hot = (np.clip((L - 650) / 700, 0, 1) * T)[:, :, None]
        light *= (T / L)[:, :, None]
        light += (T[:, :, None] - light) * (hot / 255)
        up = cv2.resize(cv2.convertScaleAbs(light), (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.add(img, up, dst=img)

        # 5) Detail tajam di atas cahaya: petir, kubus kawat, nama kekuatan, indikator isi daya
        if bolts:
            cv2.polylines(img, bolts, False, (255, 255, 240), 1, cv2.LINE_AA)
        Cn = _mul(SUDUT * R, rot.T)
        csc = F / np.maximum(F + Cn[:, 2], 0.3 * F)
        cx = self.center[0] + Cn[:, 0] * csc
        cy = self.center[1] + Cn[:, 1] * csc
        for i, j in RUSUK:
            cv2.line(img, (int(cx[i]), int(cy[i])), (int(cx[j]), int(cy[j])), (235, 235, 235), 1, cv2.LINE_AA)
        for i in range(8):
            cv2.circle(img, (int(cx[i]), int(cy[i])), max(3, int(R * 0.04 * csc[i])), (255, 255, 255), -1, cv2.LINE_AA)
        us = max(0.5, w / 1280)
        tw = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * us, 2)[0][0]
        text(img, name, (int(self.center[0] - tw / 2), int(max(cy.min() - 12 * us, 24 * us))), 0.7 * us, c_pad)
        if self.charge_k > 0 and self.ctrl is not None:
            (px, py), s = self.ctrl
            r = int(s * 0.9)
            cv2.ellipse(img, (int(px), int(py)), (r, r), -90, 0, 360 * self.charge_k, c_pad, 3, cv2.LINE_AA)
            if self.charge_k >= 1:
                pulse = int(r * (1.1 + 0.15 * math.sin(now * 12)))
                cv2.circle(img, (int(px), int(py)), pulse, c_pad, 2, cv2.LINE_AA)

        # 6) Kilat & guncangan layar saat meledak
        if flash > 0:
            c = (cp * 0.5 + 255 * 0.5) * flash * 0.22
            cv2.add(img, (float(c[0]), float(c[1]), float(c[2]), 0.0), dst=img)
        age = now - self.shake_t
        if GUNCANG and 0 <= age < 0.45:
            a = (1 - age / 0.45) ** 2
            tx, ty = self.rng.normal(0, R * 0.07 * a, 2)
            z = 1 + 0.04 * a
            M = np.array([[z, 0, (1 - z) * w / 2 + tx], [0, z, (1 - z) * h / 2 + ty]], np.float32)
            img[:] = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
