"""Retrolens - permainan TINJU: bertinju melawan robot 3D.

PUKUL: dorong tangan cepat ke arah kamera (atau sentak cepat) ke kepala / badan robot.
HINDAR: saat robot ancang-ancang, muncul tanda sasaran merah di kepalamu - GESER KEPALA keluar dari tanda itu.
TANGKIS: angkat KEDUA tangan di depan wajah saat pukulan datang (kerusakan jauh lebih kecil).
Pukulan robot meleset = robot terbuka sebentar: pukulanmu jadi dua kali lipat."""
import math
import random
from collections import deque

import cv2
import numpy as np

from games import Game, blend_circle, dim, dist, text, text_center, ui_scale
from render3d import Camera, Mesh, beam_faces, draw_faces, mesh_faces, unproject_z

# ===================== PENGATURAN =====================
NYAWA_PEMAIN = 100
NYAWA_ROBOT = 150
PUKUL_MEMBESAR = 1.18    # tangan membesar sekian kali dalam 0,15 detik = pukulan ke depan
PUKUL_CEPAT = 4.0        # atau bergerak secepat ini (x ukuran tangan per detik) = pukulan
ANCANG = 0.75            # detik ancang-ancang robot sebelum memukul (makin kecil makin sulit)
HINDAR_JARAK = 0.11      # kepala harus bergeser sejauh ini (x lebar layar) dari tanda sasaran
# ======================================================

BADAN, AKSEN, SARUNG = (150, 150, 158), (40, 140, 250), (200, 110, 40)
GELAP = (70, 70, 78)
BAHU = {-1: np.array([-140.0, -20, 0]), 1: np.array([140.0, -20, 0])}
M_KEPALA = Mesh([("box3", -62, 62, -60, 60, -55, 55)])
M_VISOR = Mesh([("box3", -50, 50, -22, 12, -60, -55)])
M_BADAN = Mesh([("box3", -115, 115, -45, 150, -55, 55)])
M_DADA = Mesh([("box3", -70, 70, -20, 80, -62, -55)])
M_LEHER = Mesh([("box3", -25, 25, -65, -40, -30, 30)])
M_ANTENA = Mesh([("box3", -5, 5, -100, -60, -5, 5)])
M_BAHU = Mesh([("box3", -38, 38, -30, 22, -45, 45)])
M_SABUK = Mesh([("box3", -118, 118, 120, 150, -60, 58)])
M_SARUNG = Mesh([("box3", -38, 38, -38, 38, -38, 38)])
KEPALA_Y = -110.0


class Tinju(Game):
    NAME = "TINJU"
    NEEDS_FACE = True
    HELP = ["TINJU: dorong tangan cepat ke depan = PUKUL kepala/badan robot | 2 tangan di depan wajah = TANGKIS",
            "Saat tanda sasaran merah muncul di kepalamu: GESER KEPALA untuk menghindar. Robot meleset = serang balik x2"]

    def __init__(self, sfx=None, scores=None):
        super().__init__(sfx, scores)
        self.cam = Camera()
        self.last_sfx = {}
        self.reset(0.0)

    def enter(self, now):
        self.reset(now)

    def reset(self, now):
        self.state, self.t0 = "siap", now
        self.hp, self.rhp = float(NYAWA_PEMAIN), float(NYAWA_ROBOT)
        self.rstate, self.rt = "diam", now + 2.2   # status robot & kapan berganti
        self.aim = None             # titik sasaran pukulan robot (layar)
        self.arm = -1               # lengan yang memukul
        self.glove = {k: self._pose(k, "diam", now) for k in (-1, 1)}
        self.open_until = -9.0      # robot terbuka (setelah meleset)
        self.flinch_t, self.flinch_dir = -9.0, 1
        self.hit_t, self.block_t, self.cracks = -9.0, -9.0, []
        self.windup_dmg = 0.0
        self.hands = {}             # riwayat tiap tangan: deque (t, telapak, ukuran)
        self.last_punch = {}
        self.gloves = []            # (titik, ukuran) sarung tangan pemain untuk digambar
        self.head = None
        self.sparks, self.popups = [], []
        self.combo, self.best_combo = 0, 0
        self.recent = []
        self.ko_t = None
        self.new_best = False
        self.score = 0

    def buttons(self, w, h):
        return self.center_buttons(["MAIN LAGI"], w, h, 0.72) if self.state in ("menang", "kalah") else []

    def click(self, label, now):
        if label == "MAIN LAGI":
            self.reset(now)

    def _play(self, ev, now, gap=0.1):
        if now - self.last_sfx.get(ev, -9) > gap:
            self.last_sfx[ev] = now
            self.sfx(ev)

    # ---------- robot ----------
    def _pose(self, side, pose, now):
        if pose == "tangkis":
            return np.array([side * 48.0, -105, -120])
        if pose == "ancang":
            return np.array([side * 185.0, -95, 70])
        bob = 8 * math.sin(now * 4 + side)
        return np.array([side * 95.0, -50 + bob, -125])

    def _robot_ai(self, now, dt):
        phase2 = self.rhp < NYAWA_ROBOT * 0.5
        st = self.rstate
        if st == "ko":
            return
        if st == "diam" and now >= self.rt and self.state == "main" and self.head is None and self.face_ok:
            self.rt = now + 0.5  # wajah belum terlihat: robot menunggu, tidak menyerang
        elif st == "diam" and now >= self.rt and self.state == "main":
            if random.random() < (0.25 if not phase2 else 0.15):
                self.rstate, self.rt = "tangkis", now + random.uniform(0.9, 1.4)
            else:
                self._windup(now, phase2)
        elif st == "tangkis" and now >= self.rt:
            self.rstate, self.rt = "diam", now + random.uniform(0.6, 1.2)
        elif st == "ancang" and now >= self.rt:
            self.rstate, self.rt = "pukul", now + 0.12
            self._play("lempar", now)
        elif st == "pukul" and now >= self.rt:
            self._impact(now)
            self.rstate, self.rt = "tarik", now + 0.3
        elif st == "tarik" and now >= self.rt:
            if phase2 and random.random() < 0.4 and self.open_until < now:  # kombinasi
                self._windup(now, phase2, quick=True)
            else:
                self.rstate, self.rt = "diam", now + (random.uniform(0.6, 1.4) if phase2 else random.uniform(1.0, 2.2))
        # Sarung robot bergerak menuju pose
        for k in (-1, 1):
            if st in ("pukul", "tarik") and k == self.arm and self.aim is not None:
                tgt = unproject_z(self.cam, self.aim[0], self.aim[1], -560) if st == "pukul" else self._pose(k, "diam", now)
                rate = 60 if st == "pukul" else 10
            elif st == "ancang" and k == self.arm:
                tgt, rate = self._pose(k, "ancang", now), 10
            elif st == "tangkis":
                tgt, rate = self._pose(k, "tangkis", now), 14
            else:
                tgt, rate = self._pose(k, "diam", now), 8
            self.glove[k] = self.glove[k] + (tgt - self.glove[k]) * min(1.0, dt * rate)

    def _windup(self, now, phase2, quick=False):
        head = self.head or (self.w / 2, self.h * 0.4)
        self.aim = (float(head[0]), float(head[1]))
        self.arm = random.choice((-1, 1))
        t = ANCANG * (0.65 if phase2 else 1.0) * (0.7 if quick else 1.0)
        self.rstate, self.rt = "ancang", now + t
        self.windup_t = now
        self.windup_dmg = 0.0

    def _guarding(self):
        """Pemain menangkis: dua tangan di dekat wajah."""
        if self.head is None or len(self.gloves) < 2:
            return False
        near = [g for g, s in self.gloves if dist(g, self.head) < 0.2 * self.w]
        return len(near) >= 2

    def _impact(self, now):
        head = self.head or (self.w / 2, self.h * 0.4)
        if dist(head, self.aim) < HINDAR_JARAK * self.w:
            if self._guarding():
                self.hp -= 3
                self.block_t = now
                self._popup("DITANGKIS!", (self.aim[0], self.aim[1] - 40), (255, 220, 120), now)
                self._play("pantul", now, 0)
            else:
                self.hp -= 15
                self.hit_t = now
                self.combo = 0
                self.cracks.append((self.aim, now, random.random()))
                self._play("bom", now, 0)
        else:
            self.open_until = now + 0.9
            self._popup("MELESET! SERANG BALIK!", (self.w / 2, self.h * 0.22), (80, 230, 80), now)
            self._play("lewat", now, 0)
        self.hp = max(0.0, self.hp)

    def _popup(self, msg, at, color, now):
        self.popups.append((msg, at[0], at[1], now, color))

    # ---------- pukulan pemain ----------
    def _robot_regions(self):
        """Daerah layar kepala & badan robot (poligon) dan sarungnya (untuk tangkisan)."""
        off = self._robot_offset(self._now)
        regs = {}
        for name, m, extra in (("kepala", M_KEPALA, (0, KEPALA_Y, 0)), ("badan", M_BADAN, (0, 0, 0))):
            P = self.cam.project(m.V + np.array(extra) + off)[0]
            regs[name] = cv2.convexHull(P.astype(np.float32))
        regs["sarung"] = []
        for k in (-1, 1):
            P = self.cam.project(M_SARUNG.V + self.glove[k] + off)[0]
            regs["sarung"].append(cv2.convexHull(P.astype(np.float32)))
        return regs

    def _robot_offset(self, now):
        k = max(0.0, 1 - (now - self.flinch_t) / 0.3)
        sway = 12 * math.sin(now * 1.7)
        if self.rstate == "ko":
            fall = min(1.0, (now - self.ko_t) / 0.8)
            return np.array([0, 140 * fall * fall, 200 * fall])
        return np.array([sway + self.flinch_dir * 25 * k, 0, 45 * k])

    def _punches(self, hands, now):
        self.gloves = []
        for i, p in enumerate(hands):
            s = max(1.0, dist(p[0], p[9]))
            palm = (sum(p[j][0] for j in (0, 5, 9, 13, 17)) / 5, sum(p[j][1] for j in (0, 5, 9, 13, 17)) / 5)
            self.gloves.append((palm, s))
            hist = self.hands.setdefault(i, deque(maxlen=12))
            hist.append((now, palm, s))
            old = next((q for q in hist if now - q[0] <= 0.15), None)
            if old is None or now - old[0] < 0.05 or self.state != "main":
                continue
            grow = s / max(1.0, old[2])
            speed = dist(palm, old[1]) / (now - old[0]) / s
            if (grow > PUKUL_MEMBESAR or speed > PUKUL_CEPAT) and now - self.last_punch.get(i, -9) > 0.35:
                self.last_punch[i] = now
                hist.clear()
                power = float(np.clip(max((grow - 1) * 5, speed / PUKUL_CEPAT), 0.6, 1.6))
                self._land(palm, power, now)

    def _land(self, at, power, now):
        regs = self._robot_regions()
        pt = (float(at[0]), float(at[1]))
        inside = lambda poly: cv2.pointPolygonTest(poly, pt, False) >= 0
        if self.rstate == "ko":
            return
        if self.rstate == "tangkis" and any(inside(g) for g in regs["sarung"]):
            self._popup("DITANGKIS ROBOT", (pt[0], pt[1] - 30), (200, 200, 200), now)
            self._play("pantul", now)
            self._sparks(pt, (200, 200, 200), 6, now)
            return
        part = "kepala" if inside(regs["kepala"]) else "badan" if inside(regs["badan"]) else None
        if part is None:
            return
        dmg = 6 * power * (1.3 if part == "kepala" else 1.0)
        counter = now < self.open_until
        if counter:
            dmg *= 2
        self.rhp = max(0.0, self.rhp - dmg)
        self.combo += 1
        self.best_combo = max(self.best_combo, self.combo)
        self.flinch_t, self.flinch_dir = now, 1 if pt[0] > self.w / 2 else -1
        self.recent = [t for t in self.recent if now - t < 1.5] + [now]
        if len(self.recent) >= 3 and self.rstate == "diam" and not counter:  # dipukul beruntun: robot bertahan
            self.rstate, self.rt = "tangkis", now + random.uniform(0.8, 1.2)
            self.recent = []
        self._sparks(pt, (0, 230, 255) if counter else (255, 255, 255), 14 if counter else 9, now)
        label = f"{int(dmg)}" + (" KRITIS!" if counter else "") + (f"  COMBO x{self.combo}" if self.combo >= 3 else "")
        self._popup(label, (pt[0], pt[1] - 30), (0, 230, 255) if counter else (255, 255, 255), now)
        self._play("pukul", now)
        if self.rstate == "ancang":
            self.windup_dmg += dmg
            if self.windup_dmg >= 12:  # dipukul keras saat ancang-ancang: serangan batal
                self.rstate, self.rt = "diam", now + 0.8
                self._popup("SERANGAN DIBATALKAN!", (self.w / 2, self.h * 0.22), (80, 230, 80), now)
        if self.rhp <= 0:
            self.rstate, self.ko_t = "ko", now
            self._play("menang", now, 0)

    def _sparks(self, at, col, n, now):
        for _ in range(n):
            a, sp = random.uniform(0, 2 * math.pi), random.uniform(150, 600)
            self.sparks.append([at[0], at[1], math.cos(a) * sp, math.sin(a) * sp, now, col])

    # ---------- per frame ----------
    def update(self, hands, labels, now, dt, w, h):
        self.w, self.h = w, h
        self._now = now
        dt = min(max(dt, 1 / 120), 0.05)
        self.cam.set(w, h, (0, -10, 0), 0.05 * math.sin(now * 0.4), 0.06, 900, zoom=1.35, cy=0.52)
        if self.faces:
            f = max(self.faces, key=lambda f: abs(f[454][0] - f[234][0]) if len(f) > 454 else 0)
            self.head = (f[1][0], f[1][1])
        elif not self.face_ok:
            self.head = (w / 2, h * 0.4)
        if self.state == "siap" and now - self.t0 > 2.2:
            self.state = "main"
        self._punches(hands, now)
        self._robot_ai(now, dt)
        if self.state == "main":
            if self.hp <= 0:
                self.state, self.t0 = "kalah", now
                self._play("kalah", now, 0)
            elif self.rstate == "ko" and now - self.ko_t > 1.6:
                secs = now - self.start_t if hasattr(self, "start_t") else 60
                self.score = int(1000 + self.hp * 10 + self.best_combo * 50 - min(600, secs * 5))
                self.new_best = self.scores.submit("tinju", self.score)
                self.state, self.t0 = "menang", now
        if self.state == "main" and not hasattr(self, "start_t"):
            self.start_t = now
        for sp in self.sparks:
            sp[0] += sp[2] * dt
            sp[1] += sp[3] * dt
            sp[3] += 900 * dt
        self.sparks = [sp for sp in self.sparks if now - sp[4] < 0.45]
        self.popups = [p for p in self.popups if now - p[3] < 1.1]
        self.cracks = [c for c in self.cracks if now - c[1] < 2.5]

    # ---------- gambar ----------
    def _robot_faces(self, now):
        off = self._robot_offset(now)
        cam = self.cam
        hit_flash = now - self.flinch_t < 0.08
        body = (235, 235, 240) if hit_flash else BADAN
        faces = []
        head_off = off + np.array([0, KEPALA_Y, 0])
        tilt = 0.25 * self.flinch_dir * max(0.0, 1 - (now - self.flinch_t) / 0.3)
        if self.rstate == "ko":
            k = min(1.0, (now - self.ko_t) / 0.8)
            head_off = head_off + np.array([60 * k, -160 * k + 300 * k * k, 0])
            tilt = 4 * k
        if now < self.open_until:
            tilt += 0.15 * math.sin(now * 18)  # pusing
        faces += mesh_faces(cam, M_BADAN, body, None, offset=off)
        faces += mesh_faces(cam, M_DADA, AKSEN, None, offset=off)
        faces += mesh_faces(cam, M_LEHER, GELAP, None, offset=off)
        faces += mesh_faces(cam, M_SABUK, GELAP, None, offset=off)
        for k in (-1, 1):
            faces += mesh_faces(cam, M_BAHU, AKSEN, None, offset=off + BAHU[k] + np.array([k * 10, -15, 0]))
        faces += mesh_faces(cam, M_KEPALA, body, None, angle=tilt, offset=head_off)
        faces += mesh_faces(cam, M_VISOR, (30, 30, 35), None, angle=tilt, offset=head_off)
        faces += mesh_faces(cam, M_ANTENA, GELAP, None, angle=tilt, offset=head_off)
        for k in (-1, 1):
            sh = BAHU[k] + off
            g = self.glove[k] + off
            elbow = (sh + g) / 2 + np.array([k * 40, 40, 30])
            faces += beam_faces(cam, sh, elbow, 22, GELAP)
            faces += beam_faces(cam, elbow, g, 20, GELAP)
            glow = self.rstate == "ancang" and k == self.arm
            faces += mesh_faces(cam, M_SARUNG, (60, 60, 230) if glow else SARUNG, None, offset=g)
        return faces, head_off, tilt

    def draw(self, img, now):
        h, w = img.shape[:2]
        s = ui_scale(w)
        faces, head_off, tilt = self._robot_faces(now)
        draw_faces(img, faces, s, lambda c, v: None)
        # Inti dada berdenyut (makin cepat saat nyawa robot tinggal sedikit)
        off = self._robot_offset(now)
        core = self.cam.project(np.array([[0, 30, -63]]) + off)[0][0]
        rate = 4 if self.rhp > NYAWA_ROBOT * 0.5 else 10
        pulse = 0.6 + 0.4 * math.sin(now * rate)
        if self.rstate != "ko":
            blend_circle(img, core, 34 * s * 1.35 * pulse, (255, 230, 80), 0.35)
            cv2.circle(img, (int(core[0]), int(core[1])), int(14 * s * 1.35), (255, 240, 180), -1, cv2.LINE_AA)
        # Mata robot menyala (merah saat ancang-ancang, redup saat pusing)
        eye_col = (60, 60, 255) if self.rstate in ("ancang", "pukul") else (255, 230, 80)
        if now < self.open_until or self.rstate == "ko":
            eye_col = (120, 120, 120)
        c, sn = math.cos(tilt), math.sin(tilt)
        for ex in (-25, 25):
            P = np.array([[ex * c - (-5) * sn, ex * sn + (-5) * c, -61]]) + head_off
            q = self.cam.project(P)[0][0]
            blend_circle(img, q, 22 * s * 1.35, eye_col, 0.35)
            cv2.circle(img, (int(q[0]), int(q[1])), max(3, int(9 * s * 1.35)), eye_col, -1, cv2.LINE_AA)
            cv2.circle(img, (int(q[0]), int(q[1])), max(1, int(3 * s * 1.35)), (255, 255, 255), -1, cv2.LINE_AA)

        # Tanda sasaran saat robot ancang-ancang
        if self.rstate == "ancang" and self.aim is not None:
            k = np.clip((now - self.windup_t) / max(0.01, self.rt - self.windup_t), 0, 1)
            r = int(HINDAR_JARAK * w * (1.6 - 0.6 * k))
            ax, ay = int(self.aim[0]), int(self.aim[1])
            cv2.circle(img, (ax, ay), r, (40, 40, 255), max(2, int(4 * s)), cv2.LINE_AA)
            cv2.circle(img, (ax, ay), int(HINDAR_JARAK * w), (40, 40, 255), max(1, int(2 * s)), cv2.LINE_AA)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cv2.line(img, (ax + dx * r // 2, ay + dy * r // 2), (ax + dx * (r + 12), ay + dy * (r + 12)),
                         (40, 40, 255), max(2, int(3 * s)), cv2.LINE_AA)
            text_center(img, "HINDAR!", ax, ay - r - 10 * s, 0.9 * s, (40, 40, 255), 3)

        # Sarung tinju pemain di tangan
        for (x, y), hs in self.gloves:
            r = int(hs * 0.75)
            cv2.ellipse(img, (int(x), int(y)), (r, int(r * 1.1)), 0, 0, 360, (30, 30, 170), -1, cv2.LINE_AA)
            cv2.ellipse(img, (int(x), int(y)), (int(r * 0.92), int(r * 1.0)), 0, 0, 360, (50, 50, 220), -1, cv2.LINE_AA)
            cv2.ellipse(img, (int(x - r * 0.3), int(y - r * 0.45)), (int(r * 0.35), int(r * 0.2)), -25, 0, 360,
                        (150, 150, 255), -1, cv2.LINE_AA)
            cv2.rectangle(img, (int(x - r * 0.7), int(y + r * 0.8)), (int(x + r * 0.7), int(y + r * 1.25)),
                          (235, 235, 235), -1)
        if self.head is not None and self._guarding():
            text_center(img, "TANGKIS", int(self.head[0]), int(self.head[1] + 0.16 * h), 0.7 * s, (255, 220, 120), 2)

        for x, y, vx, vy, t0, col in self.sparks:
            k = 1 - (now - t0) / 0.45
            cv2.line(img, (int(x), int(y)), (int(x - vx * 0.03), int(y - vy * 0.03)), col, max(1, int(3 * s * k)),
                     cv2.LINE_AA)
        for msg, x, y, t0, col in self.popups:
            text_center(img, msg, x, y - 60 * (now - t0) * s, 0.8 * s, col, 2)

        # Kena pukul: layar merah, retak, guncang
        k = 1 - (now - self.hit_t) / 0.5
        if k > 0:
            red = np.zeros_like(img)
            red[:] = (0, 0, 255)
            cv2.addWeighted(img, 1 - 0.35 * k, red, 0.35 * k, 0, dst=img)
            M = np.float32([[1, 0, random.gauss(0, 14 * k * s)], [0, 1, random.gauss(0, 14 * k * s)]])
            img[:] = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        for (cx, cy), t0, seed in self.cracks:
            a = 1 - (now - t0) / 2.5
            rnd = random.Random(seed)
            for _ in range(7):
                ang = rnd.uniform(0, 2 * math.pi)
                x, y = cx, cy
                for _ in range(4):
                    ang += rnd.uniform(-0.5, 0.5)
                    L = rnd.uniform(20, 60) * s
                    nx, ny = x + math.cos(ang) * L, y + math.sin(ang) * L
                    cv2.line(img, (int(x), int(y)), (int(nx), int(ny)), tuple(int(255 * a) for _ in range(3)),
                             max(1, int(2 * s)), cv2.LINE_AA)
                    x, y = nx, ny
        if now - self.block_t < 0.3:
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), (255, 220, 120), int(12 * s))
        self._hud(img, now, s)

    def _bar(self, img, x0, y, wd, frac, col, label, s, right=False):
        hgt = int(18 * s)
        cv2.rectangle(img, (int(x0), y), (int(x0 + wd), y + hgt), (40, 40, 40), -1)
        fw = int(wd * max(0.0, frac))
        xs = int(x0 + wd - fw) if right else int(x0)
        cv2.rectangle(img, (xs, y), (xs + fw, y + hgt), col, -1)
        cv2.rectangle(img, (int(x0), y), (int(x0 + wd), y + hgt), (230, 230, 230), max(1, int(2 * s)))
        text(img, label, (x0 + (wd - 80 * s if right else 0), y - 6 * s), 0.6 * s, (255, 255, 255), 2)

    def _hud(self, img, now, s):
        h, w = img.shape[:2]
        y = self.top + int(62 * s)
        bw = int(w * 0.34)
        self._bar(img, int(20 * s), y, bw, self.hp / NYAWA_PEMAIN, (80, 220, 80), "KAMU", s)
        self._bar(img, w - int(20 * s) - bw, y, bw, self.rhp / NYAWA_ROBOT, (60, 60, 230), "ROBOT", s, right=True)
        if self.combo >= 2:
            text_center(img, f"COMBO x{self.combo}", w / 2, y + 16 * s, 0.8 * s, (0, 230, 255), 2)
        if not self.face_ok:
            text_center(img, "model wajah tidak ada: menghindar mati, TANGKIS dengan dua tangan", w / 2, h - 60 * s,
                        0.6 * s, (200, 200, 255), 2)
        elif self.head is None:
            text_center(img, "wajah belum terlihat kamera", w / 2, h - 60 * s, 0.6 * s, (200, 200, 255), 2)
        if self.state == "siap":
            k = now - self.t0
            msg = "RONDE 1" if k < 1.2 else "BERTARUNG!"
            text_center(img, msg, w / 2, h * 0.3, 2.0 * s, (0, 255, 255), 5)
            text_center(img, "dorong tangan ke depan = pukul | geser kepala saat tanda merah = hindar", w / 2,
                        h * 0.3 + 46 * s, 0.7 * s, (255, 255, 255), 2)
        elif self.state in ("menang", "kalah"):
            dim(img, 0.45)
            win = self.state == "menang"
            text_center(img, "K.O.! KAMU MENANG!" if win else "K.O. ... ROBOT MENANG", w / 2, h * 0.34, 1.6 * s,
                        (80, 230, 80) if win else (80, 80, 255), 4)
            if win:
                text_center(img, f"SKOR: {self.score}", w / 2, h * 0.47, 1.3 * s, (255, 255, 255), 3)
                best = self.scores.best("tinju")
                text_center(img, "REKOR BARU!" if self.new_best else f"TERBAIK: {best}", w / 2, h * 0.56, 0.8 * s,
                            (80, 230, 80) if self.new_best else (220, 220, 220), 2)
            else:
                text_center(img, f"Nyawa robot tersisa {int(self.rhp)}%. Coba lagi!", w / 2, h * 0.48, 0.9 * s,
                            (255, 255, 255), 2)
            text_center(img, f"combo terbaik x{self.best_combo}", w / 2, h * 0.64, 0.7 * s, (0, 230, 255), 2)
