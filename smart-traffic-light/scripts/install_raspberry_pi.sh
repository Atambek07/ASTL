#!/usr/bin/env bash
# ============================================================================
#  install_raspberry_pi.sh — установка MVP «Умный светофор» на Raspberry Pi 4
#
#  Запуск ИЗ КАТАЛОГА ПРОЕКТА (там, где лежит config.yaml):
#
#      chmod +x scripts/install_raspberry_pi.sh
#      ./scripts/install_raspberry_pi.sh
#
#  Скрипт идемпотентный: повторный запуск не ломает уже установленное.
#  Требуется Raspberry Pi OS (Bookworm/Bullseye), пользователь с sudo.
# ============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

echo "=== 1/6. Системные пакеты ==="
sudo apt update
sudo apt install -y \
  python3-pip python3-venv python3-opencv \
  pigpio python3-pigpio python3-rpi.gpio \
  libgl1 libopenblas-dev libjpeg-dev \
  v4l-utils

echo "=== 2/6. Демон pigpio (детерминированный GPIO) ==="
sudo systemctl enable --now pigpiod
sleep 1
if command -v pigs >/dev/null 2>&1; then
  pigs t || echo "ВНИМАНИЕ: pigpiod не отвечает — будет использован RPi.GPIO"
fi

echo "=== 3/6. Виртуальное окружение (с доступом к apt-OpenCV) ==="
if [ ! -d ".venv" ]; then
  python3 -m venv --system-site-packages .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip

echo "=== 4/6. Python-зависимости ==="
pip install -r requirements.txt

echo "=== 5/6. Рантайм TensorFlow Lite ==="
if python -c "import tflite_runtime" 2>/dev/null; then
  echo "tflite-runtime уже установлен"
elif python -c "import ai_edge_litert" 2>/dev/null; then
  echo "ai-edge-litert уже установлен"
else
  if ! pip install tflite-runtime; then
    echo "tflite-runtime не установился — пробую ai-edge-litert..."
    if ! pip install ai-edge-litert; then
      echo "ai-edge-litert не установился — ставлю полный tensorflow (долго)..."
      pip install tensorflow
    fi
  fi
fi

echo "=== 6/6. Самопроверка ==="
python scripts/selftest.py

cat <<'EOF'

============================================================================
 ГОТОВО. Дальше:
   1) Проверьте камеру:   ls /dev/video*     (USB)
                          libcamera-hello -t 0   (CSI)
   2) Активируйте venv:   source .venv/bin/activate
   3) Запустите демо:     python webapp.py --config config.yaml --host 0.0.0.0
   4) Откройте в браузере: http://<IP-адрес-Pi>:5000
   5) Автозапуск: см. RASPBERRY_PI_4_DEPLOY.md, раздел «Автозапуск».
============================================================================
EOF
