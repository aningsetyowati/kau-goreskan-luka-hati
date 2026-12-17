
"""Utilitas tangan: kerangka MediaPipe & deteksi jari yang tegak.
Landmark `p` = list 21 titik (x, y) dalam piksel."""
import math

# pasangan titik untuk menggambar kerangka tangan (21 landmark MediaPipe)
KERANGKA = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
            (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def fingers_up(p):
    """[jempol, telunjuk, tengah, manis, kelingking] -> True kalau tegak. Tidak bergantung arah tangan."""
    s = max(1.0, d(p[0], p[9]))
    up = [d(p[4], p[17]) > d(p[3], p[17]) * 1.05 and d(p[4], p[5]) > 0.55 * s]
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        up.append(d(p[tip], p[0]) > d(p[pip], p[0]) * 1.12)
    return up
