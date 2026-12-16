#!/usr/bin/env bash
# Retrolens - nyalakan / matikan aplikasi dengan satu perintah.
#
#   ./retrolens.sh on       -> nyalakan dengan kamera Mac (otomatis siapkan venv & library kalau belum ada)
#   ./retrolens.sh on cam   -> kamera Mac (dicari lewat nama, tidak tertukar walau iPhone tersambung)
#   ./retrolens.sh on cam 1 -> kamera iPhone (Continuity Camera)
#   ./retrolens.sh on 2     -> nomor kamera langsung (lihat ./retrolens.sh kamera)
#   ./retrolens.sh on http://192.168.1.5:8080/video  -> pakai kamera HP lewat Wi-Fi
#   ./retrolens.sh on 1 --virtual  -> sekalian kirim ke kamera virtual OBS (Zoom / Meet)
#   ./retrolens.sh off      -> matikan
#   ./retrolens.sh status   -> cek sedang ON atau OFF
#   ./retrolens.sh kamera   -> lihat semua kamera yang terdeteksi beserta nomornya
#   ./retrolens.sh web      -> server web + pilih game di terminal: 1 SIHIR, 2 RACING TEAM, 3 MECHA RAKSASA
#   ./retrolens.sh web mecha  -> langsung buka MECHA RAKSASA (juga: sihir, racing)
#                              SIHIR: http://localhost:8765/web/   RACING TEAM: http://localhost:8765/web/racing/
#                              MECHA RAKSASA: http://localhost:8765/web/mecha/
#   ./retrolens.sh web off  -> matikan server web

set -uo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
APP="$DIR/main.py"
PY="$DIR/venv/bin/python"
LOG="$DIR/retrolens.log"
FACE_MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

# PID proses main.py milik folder ini (dicocokkan lewat path lengkap).
app_pids() {
  ps -A -ww -o pid= -o command= | T="$APP" awk 'index($0, ENVIRON["T"]) { print $1 }'
}

setup() {
  if [ ! -x "$PY" ]; then
    echo "Membuat virtual environment..."
    if command -v uv >/dev/null 2>&1; then
      uv venv "$DIR/venv" || exit 1
    else
      python3 -m venv "$DIR/venv" || exit 1
    fi
  fi

  if ! "$PY" -c "import cv2, mediapipe, numpy, PIL, pymunk, sounddevice" >/dev/null 2>&1; then
    echo "Menginstall library (sekali saja)..."
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python "$PY" -r "$DIR/requirements.txt" || exit 1
    else
      "$PY" -m pip --version >/dev/null 2>&1 || "$PY" -m ensurepip --upgrade || exit 1
      "$PY" -m pip install -r "$DIR/requirements.txt" || exit 1
    fi
  fi

  if [ ! -f "$DIR/face_landmarker.task" ]; then
    echo "Mengunduh model filter wajah (sekali saja)..."
    if curl -fsSL -o "$DIR/face_landmarker.task.tmp" "$FACE_MODEL_URL"; then
      mv "$DIR/face_landmarker.task.tmp" "$DIR/face_landmarker.task"
    else
      rm -f "$DIR/face_landmarker.task.tmp"
      echo "Gagal mengunduh model wajah. Filter wajah tidak bisa dipakai, fitur lain tetap jalan."
    fi
  fi
}

on() {
  local cam="" virtual="" args=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --virtual) virtual=1; args+=(--virtual) ;;
      cam)
        # cam = kamera Mac, cam 0 = kamera Mac, cam 1 = kamera iPhone
        case "${2:-}" in
          1) cam="iphone"; shift ;;
          0) cam="mac"; shift ;;
          *) cam="mac" ;;
        esac
        args+=("$cam") ;;
      *)  cam="$1"; args+=("$1") ;;
    esac
    shift
  done

  if [ -n "$(app_pids)" ]; then
    echo "Retrolens sudah ON. Untuk ganti kamera: ./retrolens.sh off, lalu on lagi."
    return
  fi

  setup
  if [ -n "$virtual" ] && ! "$PY" -c "import pyvirtualcam" >/dev/null 2>&1; then
    echo "Menginstall pyvirtualcam untuk kamera virtual (sekali saja)..."
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python "$PY" pyvirtualcam || exit 1
    else
      "$PY" -m pip install pyvirtualcam || exit 1
    fi
  fi

  cd "$DIR" || exit 1
  nohup "$PY" -u "$APP" ${args[@]+"${args[@]}"} >"$LOG" 2>&1 &
  local pid=$!

  echo "Menyalakan Retrolens..."
  # Tunggu sampai model & kamera siap (maks ~15 detik).
  for _ in $(seq 1 30); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "Gagal menyala. Log terakhir:"
      tail -n 20 "$LOG"
      exit 1
    fi
    if grep -q "Membuka Kamera" "$LOG" 2>/dev/null; then
      break
    fi
    sleep 0.5
  done

  local used
  used="$(sed -n 's/^Kamera dipakai: //p' "$LOG" | tail -n 1)"
  echo "Retrolens ON (kamera: ${used:-${cam:-mac}}${virtual:+, + kamera virtual}). Matikan dengan: ./retrolens.sh off"
  if [ -n "$virtual" ]; then
    sleep 2
    grep -E "Kamera virtual|pyvirtualcam" "$LOG" | tail -n 3
  fi
}

off() {
  local pids
  pids="$(app_pids)"
  if [ -z "$pids" ]; then
    echo "Retrolens sudah OFF."
    return
  fi

  # shellcheck disable=SC2086
  kill $pids 2>/dev/null

  # Beri waktu app melepas kamera; paksa berhenti kalau lewat 5 detik.
  for _ in $(seq 1 20); do
    [ -z "$(app_pids)" ] && break
    sleep 0.25
  done
  pids="$(app_pids)"
  # shellcheck disable=SC2086
  [ -n "$pids" ] && kill -9 $pids 2>/dev/null

  echo "Retrolens OFF."
}

status() {
  if [ -n "$(app_pids)" ]; then
    echo "Retrolens ON."
  else
    echo "Retrolens OFF."
  fi
}

WEB_PORT=8765
WEB_URL="http://localhost:$WEB_PORT/web/"

# PID server web milik folder ini
web_pids() {
  ps -A -ww -o pid= -o command= | D="$DIR" awk 'index($0, "http.server") && index($0, ENVIRON["D"]) { print $1 }'
}

web() {
  local pilih; pilih="$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')"
  if [ "$pilih" = "off" ]; then
    local pids; pids="$(web_pids)"
    if [ -n "$pids" ]; then kill $pids 2>/dev/null; echo "Server web dimatikan."; else echo "Server web sudah mati."; fi
    return
  fi
  if [ ! -f "$DIR/hand_landmarker.task" ]; then
    echo "File hand_landmarker.task tidak ada di $DIR"; exit 1
  fi
  if [ -z "$(web_pids)" ]; then
    local py="python3"; [ -x "$PY" ] && py="$PY"
    nohup "$py" -m http.server "$WEB_PORT" --bind 127.0.0.1 --directory "$DIR" >"$DIR/web.log" 2>&1 &
    sleep 0.7
    if [ -z "$(web_pids)" ]; then echo "Server web gagal jalan, lihat $DIR/web.log"; exit 1; fi
  fi
  # pilih game: dari argumen (sihir / racing / mecha / 1-3), atau ditanya kalau dijalankan di terminal
  if [ -z "$pilih" ] && [ -t 0 ]; then
    echo "Pilih game web:"
    echo "  1) SIHIR          sihir tangan: lingkaran rune, portal, bola api"
    echo "  2) RACING TEAM    rakit kendaraan 3D, kemudi dengan tangan"
    echo "  3) MECHA RAKSASA  jadi robot raksasa, gerak dengan badan"
    printf "Nomor [1-3, Enter = 1]: "
    read -r pilih || pilih=""
    pilih="$(printf '%s' "$pilih" | tr '[:upper:]' '[:lower:]' | tr -d ' ')"
  fi
  local url judul
  case "$pilih" in
    2|racing)  url="${WEB_URL}racing/"; judul="RACING TEAM" ;;
    3|mecha)   url="${WEB_URL}mecha/";  judul="MECHA RAKSASA" ;;
    ""|1|sihir) url="$WEB_URL";         judul="SIHIR" ;;
    *) echo "Pilihan '$pilih' tidak dikenal, membuka SIHIR."; url="$WEB_URL"; judul="SIHIR" ;;
  esac
  echo "Server web jalan (matikan: ./retrolens.sh web off). Membuka $judul: $url"
  echo "Semua game: SIHIR $WEB_URL | RACING TEAM ${WEB_URL}racing/ | MECHA RAKSASA ${WEB_URL}mecha/"
  echo "Langsung pilih lain kali: ./retrolens.sh web sihir | racing | mecha"
  echo "Pertama kali butuh internet untuk mengunduh three.js & MediaPipe."
  command -v open >/dev/null 2>&1 && open "$url"
}

case "${1:-}" in
  on|start)   shift; on "$@" ;;
  off|stop)   off ;;
  status)     status ;;
  kamera)     setup; "$PY" "$DIR/cek_kamera.py" "${@:2}" ;;
  web)        web "${2:-}" ;;
  *)
    echo "Pakai: ./retrolens.sh on [cam | cam 1 | nomor | URL] [--virtual] | off | status | kamera | web [sihir | racing | mecha | off]"
    echo "  cam = kamera Mac, cam 1 = kamera iPhone, 0/1/2... = nomor kamera, atau URL stream HP"
    exit 1
    ;;
esac
