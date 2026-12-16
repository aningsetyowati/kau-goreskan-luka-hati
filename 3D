"""Retrolens - penggambar 3D sederhana (2.5D) untuk permainan: balok/silinder/kotak, kamera perspektif,
tekstur yang dipetakan perspektif, dan cahaya. Dipakai MENARA, HOCKEY, dll."""
import math

import cv2
import numpy as np

CAHAYA = np.array([-0.45, -1.0, -0.55]) / np.linalg.norm([-0.45, -1.0, -0.55])  # arah ke sumber cahaya


def grain(seed, natural, h=64, w=128):
    """Tekstur serat kayu (pengali terang 0.7-1.1), serat memanjang searah lebar."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    warp = sum(rng.uniform(3, 8) * np.sin(x / w * rng.uniform(2, 5) + rng.uniform(0, 6)) for _ in range(3))
    rings = np.sin((y + warp) * 2 * math.pi / (h * rng.uniform(0.5, 0.8)))  # 1-2 lingkar tahun per sisi
    fib = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=9, sigmaY=0.7)
    fib /= max(1e-3, float(fib.std()))  # serat halus memanjang
    amp = 0.07 if natural else 0.035
    return np.clip(0.97 + amp * (0.7 * rings + 0.6 * fib), 0.75, 1.1)


class Mesh:
    """Sisi-sisi 3D sebuah balok (koordinat lokal, y ke bawah, z ke dalam layar)."""

    def __init__(self, parts, depth=70):
        DZ = depth
        V, faces = [], []  # faces: (indeks awal, jumlah titik, normal, bertekstur?)

        def add(pts, n, tex):
            faces.append((len(V), len(pts), np.array(n, np.float32), tex))
            V.extend(pts)

        for p in parts:
            if p[0] == "poly":
                pts = np.array(p[1], np.float32)
                c = pts.mean(0)
                k = len(pts)
                add([(x, y, -DZ / 2) for x, y in pts], (0, 0, -1), k == 4)
                add([(x, y, DZ / 2) for x, y in pts], (0, 0, 1), k == 4)
                for i in range(k):
                    a, b = pts[i], pts[(i + 1) % k]
                    n = np.array([b[1] - a[1], -(b[0] - a[0])])
                    n /= np.linalg.norm(n)
                    if np.dot(n, (a + b) / 2 - c) < 0:
                        n = -n
                    add([(a[0], a[1], -DZ / 2), (b[0], b[1], -DZ / 2), (b[0], b[1], DZ / 2), (a[0], a[1], DZ / 2)],
                        (n[0], n[1], 0), True)
            elif p[0] == "box3":  # kotak bebas: x0, x1, y0, y1, z0, z1
                _, x0, x1, y0, y1, z0, z1 = p
                add([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], (0, 0, -1), True)
                add([(x1, y0, z1), (x0, y0, z1), (x0, y1, z1), (x1, y1, z1)], (0, 0, 1), True)
                add([(x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (x0, y0, z0)], (0, -1, 0), True)
                add([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, 1, 0), True)
                add([(x0, y0, z1), (x0, y0, z0), (x0, y1, z0), (x0, y1, z1)], (-1, 0, 0), True)
                add([(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)], (1, 0, 0), True)
            else:
                _, cx, cy, r, hh = p[:5]
                m = p[5] if len(p) > 5 else 16
                ang = [2 * math.pi * i / m for i in range(m)]
                top = [(cx + r * math.cos(a), cy - hh / 2, r * math.sin(a)) for a in ang]
                bot = [(cx + r * math.cos(a), cy + hh / 2, r * math.sin(a)) for a in ang]
                add(top, (0, -1, 0), False)
                add(bot, (0, 1, 0), False)
                for i in range(m):
                    j = (i + 1) % m
                    am = (ang[i] + ang[j]) / 2 if j else (ang[i] + 2 * math.pi) / 2
                    add([top[i], top[j], bot[j], bot[i]], (math.cos(am), 0, math.sin(am)), False)
        self.V = np.array(V, np.float32)
        self.faces = faces


class Camera:
    def set(self, w, h, target, yaw, pitch, distance, zoom=1.2, cy=0.55):
        t = np.array(target, np.float64)
        self.E = t + distance * np.array([math.sin(yaw) * math.cos(pitch), -math.sin(pitch),
                                          -math.cos(yaw) * math.cos(pitch)])
        F = t - self.E
        self.F = F / np.linalg.norm(F)
        R = np.cross(self.F, [0, -1, 0])
        self.R = R / np.linalg.norm(R)
        self.U = np.cross(self.R, self.F)
        self.f = distance * min(w / 1280, h / 720) * zoom
        self.c = (w / 2, h * cy)

    def project(self, P):
        d = P - self.E
        z = np.maximum(d @ self.F, 1.0)
        return np.stack([self.c[0] + self.f * (d @ self.R) / z, self.c[1] - self.f * (d @ self.U) / z], -1), z

    def unproject(self, sx, sy):
        """Titik layar -> titik di bidang z = 0 (bidang tempat balok bergerak)."""
        D = self.R * (sx - self.c[0]) / self.f - self.U * (sy - self.c[1]) / self.f + self.F
        t = -self.E[2] / D[2]
        P = self.E + t * D
        return float(P[0]), float(P[1])

    def unproject_y(self, sx, sy, y0=0.0):
        """Titik layar -> titik di bidang datar y = y0 (misalnya permukaan meja). Kembalikan (x, z)."""
        D = self.R * (sx - self.c[0]) / self.f - self.U * (sy - self.c[1]) / self.f + self.F
        if abs(D[1]) < 1e-6:
            return None
        t = (y0 - self.E[1]) / D[1]
        P = self.E + t * D
        return float(P[0]), float(P[2])


def unproject_z(cam, sx, sy, z0):
    """Titik layar -> titik 3D di bidang z = z0 (bidang tegak sejajar layar)."""
    D = cam.R * (sx - cam.c[0]) / cam.f - cam.U * (sy - cam.c[1]) / cam.f + cam.F
    t = (z0 - cam.E[2]) / D[2]
    return cam.E + t * D


def beam_faces(cam, a, b, r, color, edge=None):
    """Batang kotak miring dari titik 3D a ke b (tebal 2r), misalnya lengan robot."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    u = b - a
    L = np.linalg.norm(u)
    if L < 1e-3:
        return []
    u /= L
    v = np.cross(u, [0, 0, 1.0])
    if np.linalg.norm(v) < 1e-3:
        v = np.cross(u, [0, 1.0, 0])
    v /= np.linalg.norm(v)
    w = np.cross(u, v)
    corners = [(sv, sw) for sv, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    A = [a + r * (sv * v + sw * w) for sv, sw in corners]
    B = [b + r * (sv * v + sw * w) for sv, sw in corners]
    quads = [([A[i], A[(i + 1) % 4], B[(i + 1) % 4], B[i]],
              (corners[i][0] + corners[(i + 1) % 4][0]) / 2 * v + (corners[i][1] + corners[(i + 1) % 4][1]) / 2 * w)
             for i in range(4)]
    quads += [(A[::-1], -u), (B, u)]
    out = []
    for pts, n in quads:
        P = np.array(pts)
        n = n / max(1e-6, np.linalg.norm(n))
        if np.dot(n, cam.E - P.mean(0)) <= 0:
            continue
        S, Z = cam.project(P)
        out.append((float(Z.mean()), S, color, None, shade_of(n), edge))
    return out


def xform(V, angle, pos, spin=0.0, scale=1.0):
    """Balok lokal -> dunia: putar sekitar sumbu y (pamer), skala, putar sekitar z (sudut fisika), geser."""
    if spin:
        c, s = math.cos(spin), math.sin(spin)
        V = np.stack([V[:, 0] * c + V[:, 2] * s, V[:, 1], -V[:, 0] * s + V[:, 2] * c], 1)
    c, s = math.cos(angle), math.sin(angle)
    x, y = V[:, 0] * scale, V[:, 1] * scale
    return np.stack([x * c - y * s + pos[0], x * s + y * c + pos[1], V[:, 2] * scale], 1)


def rot_n(n, angle, spin=0.0):
    x, y, z = n
    if spin:
        c, s = math.cos(spin), math.sin(spin)
        x, z = x * c + z * s, -x * s + z * c
    c, s = math.cos(angle), math.sin(angle)
    return np.array([x * c - y * s, x * s + y * c, z])


def fill_tex(img, quad, tex, shade):
    """Isi segi empat (layar) dengan tekstur yang dipetakan perspektif, dikalikan terang."""
    hh, ww = img.shape[:2]
    x0, y0 = np.floor(quad.min(0)).astype(int)
    x1, y1 = np.ceil(quad.max(0)).astype(int) + 1
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(ww, x1), min(hh, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    th, tw = tex.shape[:2]
    dst = (quad - (x0, y0)).astype(np.float32)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]), dst)
    warped = cv2.warpPerspective(tex, H, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [np.round(dst).astype(np.int32)], 255)
    roi = img[y0:y1, x0:x1]
    np.copyto(roi, cv2.convertScaleAbs(warped, alpha=shade), where=mask[:, :, None] > 0)




def shade_of(n):
    return 0.42 + 0.68 * max(0.0, float(np.dot(n, CAHAYA)))


def draw_faces(img, faces, s, texture):
    """faces: (kedalaman, titik layar, warna, varian tekstur atau None, terang, garis tepi atau None).
    Digambar dari yang terjauh. texture(warna, varian) -> gambar tekstur."""
    faces.sort(key=lambda f: -f[0])
    for _, pts, color, variant, shade, edge in faces:
        ip = np.round(pts).astype(np.int32)
        if variant is not None and len(pts) == 4:
            fill_tex(img, pts, texture(color, variant), shade)
        else:
            cv2.fillPoly(img, [ip], tuple(min(255, int(c * shade)) for c in color), cv2.LINE_AA)
        if edge is not False:
            col = edge if edge is not None else tuple(int(c * shade * 0.55) for c in color)
            cv2.polylines(img, [ip], True, col, max(1, int((2.5 if edge else 1.2) * s)), cv2.LINE_AA)


def mesh_faces(cam, m, color, variant, angle=0.0, pos=(0, 0), spin=0.0, scale=1.0, edge=None, offset=None):
    """Sisi-sisi mesh yang menghadap kamera, siap untuk draw_faces. offset = geser 3D tambahan (x, y, z)."""
    W = xform(m.V, angle, pos, spin, scale)
    if offset is not None:
        W = W + np.asarray(offset, np.float32)
    S, Z = cam.project(W)
    out = []
    for start, k, n, tex in m.faces:
        P = W[start:start + k]
        nw = rot_n(n, angle, spin)
        if np.dot(nw, cam.E - P.mean(0)) <= 0:
            continue
        out.append((float(Z[start:start + k].mean()), S[start:start + k], color, variant if tex else None,
                    shade_of(nw), edge))
    return out
