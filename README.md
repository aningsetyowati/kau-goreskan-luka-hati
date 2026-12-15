# Kau Goreskan Luka Hati — VibeCam

Website kamera interaktif berbasis HTML, CSS, dan JavaScript untuk GitHub Pages.

## Fitur
- Kamera depan dengan pratinjau mirror.
- Deteksi dua tangan menggunakan MediaPipe Tasks Vision.
- Heart Hands (eksperimental) → Love Explosion.
- Rock On pada kedua tangan → Disco Overload.
- Double Thumbs Down → Rain Apocalypse.
- Musik instrumental orisinal yang disintesis langsung oleh Web Audio API.
- Kontrol putar/jeda/berhenti dan volume musik.
- Efek manual untuk mencoba Love, Disco, dan Rain.
- Ambil foto dan unduh hasil sebagai PNG.

## Menjalankan di GitHub Pages
1. Buka **Settings → Pages**.
2. Pilih **Deploy from a branch**.
3. Pilih branch **main** dan folder **/(root)**, lalu Save.
4. Buka: https://aningsetyowati.github.io/kau-goreskan-luka-hati/

## Catatan penting
- Kamera membutuhkan HTTPS (GitHub Pages sudah menggunakan HTTPS) atau localhost.
- Klik **Putar Musik** untuk memulai audio. Browser biasanya memblokir audio otomatis sebelum ada interaksi pengguna.
- Klik **Mulai Kamera** dan izinkan akses kamera.
- Model gesture dimuat dari CDN saat kamera dimulai; koneksi internet diperlukan.
- Deteksi bentuk hati merupakan pendekatan eksperimental berbasis posisi landmark tangan, sehingga akurasinya bergantung pada sudut, jarak, dan pencahayaan.
- Foto diproses di browser dan tidak diunggah ke server.
- Musik adalah melodi instrumental sintetis orisinal, bukan salinan lagu komersial.

## Struktur
```
.
├── index.html
└── README.md
```
