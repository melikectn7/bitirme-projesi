#!/usr/bin/env bash
# Raspberry Pi 5 (64-bit Bookworm/Trixie) tek komutluk kurulum ve systemd aktivasyonu.
# Kullanim: bash deploy/install_rpi5.sh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "[1/5] Sistem bagimliliklari kuruluyor..."
sudo apt-get update
sudo apt-get install -y build-essential cmake libopencv-dev nlohmann-json3-dev python3-venv

echo "[2/5] PyTorch'suz Python calisma ortami olusturuluyor..."
cd "$PROJECT_DIR"
python3 -m venv venv
venv/bin/pip install --upgrade pip
venv/bin/pip install -r requirements.txt

echo "[3/5] C++17 kenar cekirdegi derleniyor..."
cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j4

echo "[4/5] 4/4 dogrulama kosumu calistiriliyor..."
venv/bin/python scripts/validate_decisions.py

echo "[5/5] systemd servisleri yukleniyor..."
sed "s|/home/pi/bitirme_projesi|$PROJECT_DIR|g" deploy/edge-ai-daemon.service | sudo tee /etc/systemd/system/edge-ai-daemon.service >/dev/null
sed "s|/home/pi/bitirme_projesi|$PROJECT_DIR|g" deploy/edge-ai-core.service   | sudo tee /etc/systemd/system/edge-ai-core.service   >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable edge-ai-daemon.service edge-ai-core.service

echo ""
echo "[TAMAM] Kurulum bitti. Telegram/WhatsApp icin .env dosyasini doldurup servisleri baslatin:"
echo "  sudo systemctl start edge-ai-daemon edge-ai-core"
echo "  journalctl -u edge-ai-daemon -u edge-ai-core -f"
