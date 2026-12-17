# Retrolens - Luka Hati

Efek kamera real-time berbasis gestur tangan (Python + OpenCV + MediaPipe) untuk tren "luka hati".
Semua visual dan suara dibuat lewat kode (tanpa file gambar/audio).

## Gestur
| Gestur | Efek |
|---|---|
| **Love jari** (jempol menyilang telunjuk) | hati merah utuh berdenyut muncul di atas jarimu |
| Love, lalu **kepalkan tangan** | hati **retak** terbelah dua, serpihan jatuh, kaca pecah, layar berguncang |
| **Telunjuk ke atas** lalu gerakkan | **goresan cakar** merah di layar + tetesan darah |
| (otomatis) | layar jadi dingin & gelap, kelopak merah jatuh di belakang badan, piano sedih |

Tombol: `1` mode luka, `2` mode efek lama (kalau `efek.py` ada), `Spasi` paksa retak,
`b` balik masker badan, `m` bisukan suara, `l` label tangan, `q`/`Esc` keluar.

## Struktur
```
retrolens-luka-hati/
├── main.py            # kamera, MediaPipe (tangan + segmentasi badan), loop utama
├── luka.py            # efek LUKA HATI (gestur, sprite hati, goresan, suara numpy)
├── jari.py            # deteksi jari tegak + kerangka tangan
├── efek.py            # (opsional) file efek badai/cinta/disko/listrik/aura milikmu
├── models/            # model MediaPipe diunduh otomatis saat pertama jalan
├── tests/uji_sintetis.py   # uji tanpa kamera -> tests/hasil_*.png
├── requirements.txt
└── .gitignore
```

## Menjalankan
Butuh Python 3.9 - 3.12 dan webcam.
```bash
git clone https://github.com/USERNAME/retrolens-luka-hati.git
cd retrolens-luka-hati
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```
Pertama kali jalan, model (~10 MB) diunduh otomatis ke `models/` (butuh internet).

Opsi: `--kamera 1`, `--tanpa-badan` (lebih ringan), `--tanpa-suara`, `--lebar 1920 --tinggi 1080`.

## Tips
- Kalau kelopak muncul di DEPAN badan, tekan `b`.
- Berat? pakai `--tanpa-badan` atau kecilkan `LEBAR_KERJA` di `luka.py`.
- Tidak ada suara? pastikan `sounddevice` terpasang; pakai `--tanpa-suara` untuk mematikan.
- macOS: izinkan Terminal mengakses kamera di System Settings.
