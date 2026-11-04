---
title: "Умный светофор — Руководство пользователя и техническое описание"
subtitle: "MVP v1.0 (edge, Raspberry Pi 4)"
author: "Инженерный отдел"
lang: ru-RU
---

# Умный светофор: руководство пользователя и техническое описание

## 1. Суть проекта и метрика Person-Throughput

«Умный светофор» — edge-система динамического управления фазами светофорного
объекта на базе Raspberry Pi 4 Model B. Система оптимизирует **пропускную
способность людей**, а не машин — через метрику **Person-Throughput (PT)**.

```
PT_фазы = Σ (count_vehicle_class × occupancy_class) + Σ пешеходов
```

Коэффициенты вместимости (настраиваются в `config.yaml`):

| Класс | Коэффициент | Комментарий |
|---|---|---|
| passenger_car | 1.2 | средняя загрузка |
| bus | 35.0 | маршрутный автобус |
| truck | 1.1 | водитель + пассажир |
| motorcycle | 1.0 | водитель |
| bicycle | 1.0 | велосипедист |
| pedestrian | 1.0 | пешеход |
| emergency_vehicle | 0.0 | спецтранспорт — событие, приоритет |

**Алгоритм:** адаптивный конечный автомат (FSM) сглаживает спрос EMA,
соблюдает минимальный/максимальный зелёный, жёлтый и очистку перекрёстка,
а затем выбирает фазу по PT. Дополнительно работают:

* **gap-out** — на текущей стороне пусто, на другой есть очередь;
* **demand_switch** — конкурент устойчиво перевешивает по PT;
* **max_green** — конкурент ждёт слишком долго;
* **fairness** — защита от «голодания» фазы (`max_red_wait`);
* **EV** — спецтранспорт подтверждается несколькими кадрами, затем получает
  приоритет; на текущей стороне он удерживает зелёный не дольше `ev_hold_max`.

Для стендового MVP кадр делится двумя зонами фаз A/B. Ось границы задаётся
`phase_split_axis` (`vertical` — A слева/B справа, `horizontal` — A сверху/B
снизу), положение — `phase_split_fraction`, дребезг убирает `phase_deadband`.
В боевой версии каждая камера → свой подход 1:1.

---

## 2. Состав пакета

```
smart-traffic-light/
├── README.md                # быстрый старт
├── config.yaml              # настройки
├── detector.py              # CV-модуль (TFLite + OpenCV)
├── decision_engine.py       # FSM и метрика PT
├── gpio_controller.py       # управление реле
├── main.py                  # главный цикл
├── requirements.txt
├── HARDWARE_WIRING.md       # схема подключения
├── USER_GUIDE.md            # этот документ
├── scripts/get_yolov8n_tflite.py
├── models/                  # yolov8n_int8.tflite (уже здесь)
└── test_video.mp4           # тестовое видео (скопируйте отдельно)
```

---

## 3. Часть I. Запуск на НОУТБУКЕ (отладка без железа)

> Здесь нет реле и пинов — GPIO автоматически уйдёт в **MOCK-эмуляцию**,
> но детекция, FSM и отрисовка работают в полном объёме. Это лучший способ
> проверить алгоритм и модель до установки на Pi.

### Шаг 1. Установите Python 3.9+

- **Windows:** установите с python.org (галка «Add to PATH»).
- **Linux (Ubuntu/Debian):** `sudo apt install python3 python3-pip python3-venv`
- **macOS:** `brew install python` или установите с python.org.

### Шаг 2. Откройте терминал и скопируйте проект

```bash
cd /путь/к/вашей/папке
git clone <ваш-репозиторий> smart-traffic-light   # или просто скопируйте папку
cd smart-traffic-light
```

### Шаг 3. Создайте виртуальное окружение и поставьте зависимости

**Linux/macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

Установка пакетов:
```bash
pip install --upgrade pip
pip install -r requirements-laptop.txt
# requirements-laptop.txt ставит OpenCV с GUI, TensorFlow (TFLite внутри),
# Flask и базовые зависимости. Для сервера без монитора см. раздел 5.
```

Проверка:
```bash
python -c "import cv2, numpy, yaml; print('OK', cv2.__version__)"
```

### Шаг 4. Проверьте наличие модели

В папке уже должна лежать `models/yolov8n_int8.tflite`. Если нет:
```bash
python scripts/get_yolov8n_tflite.py        # скачает готовую модель
# или:  python scripts/get_yolov8n_tflite.py --weights yolov8n.pt
```
> Без модели программа **не падает** — включится синтетический MockDetector
> и пойдёт демо-режим (помечается в логе как «demo без ИИ»). Принудительно
> демо-детектор включается через `detector_mode: mock` в `config.yaml`.

### Шаг 5. Проверьте/положите тестовое видео

Файл `test_video.mp4` большой и **не хранится в Git** — скопируйте его
отдельно или сгенерируйте синтетический ролик:

```bash
python scripts/make_synthetic_video.py
# получится test_video_synth.mp4; укажите его в config.yaml:
# video_path: "./test_video_synth.mp4"
# detector_mode: mock
```

> Синтетический ролик — проверка конвейера, а не качества YOLO: нарисованные
> объекты COCO-модель может не распознать. Для реальной детекции используйте
> `test_video.mp4` или камеру и `detector_mode: auto`.

Можете заменить его своим роликом с перекрёстка.

Убедитесь, что в `config.yaml`:
```yaml
mode: test
video_path: "./test_video.mp4"
video_loop: true
show_video: true
```

### Шаг 6. Запуск

```bash
python main.py --config config.yaml
```

**Что увидите:** окно с детекциями (bounding boxes), панель с метриками
`PT-A / PT-B`, текущим состоянием FSM (`GREEN_A` → `AMBER_A` → ...) и
вертикальной линией границы фаз. В консоли — лог событий переключения фаз.

**Выход:** `ESC` в окне или `Ctrl+C` в терминале.

> **Headless (сервер без монитора):** в `config.yaml` поставьте
> `show_video: false` — метрики увидите в логе: `tail -f logs/app.log`.

---

## 4. Часть II. Запуск на RASPBERRY PI (полный цикл с реле)

> **Самый подробный вариант — [RASPBERRY_PI_4_DEPLOY.md](RASPBERRY_PI_4_DEPLOY.md):**
> список покупок, схема проводов, запись SD, автозапуск и сценарий демонстрации.
> Ниже — краткая версия.

### Шаг 0. Подготовка SD-карты и ОС

1. Запишите **Raspberry Pi OS (64-bit) Lite** (без рабочего стола) на SD-карту
   (официальный Raspberry Pi Imager).
2. В настройках Imager включите SSH, задайте имя пользователя/пароль, WiFi (если нужно).
3. Вставьте SD, включите Pi, найдите IP и подключитесь:
   ```bash
   ssh pi@<ip-pi>
   ```

### Шаг 1. Обновление системы и базовые пакеты

```bash
sudo apt update
sudo apt upgrade -y
sudo apt install -y python3-pip python3-venv git curl
```

### Шаг 2. Установка опенсорсных библиотек (быстрее через apt, чем pip)

```bash
sudo apt install -y python3-opencv libopenblas-dev libgl1
```

### Шаг 3. Установка pigpio (демон GPIO) и запуск

```bash
sudo apt install -y pigpio python3-pigpio python3-rpi.gpio
sudo systemctl enable --now pigpiod
pigs t            # проверка: должен вывести "1000"
```

> Ролик-демонов: если pigpiod не запущен, программа автоматически использует
> RPi.GPIO (без демона), а при отсутствии железа — MOCK. Но для точности
> включения реле рекомендуем pigpio.

### Шаг 4. Скопируйте проект на Pi

```bash
cd ~
git clone <ваш-репозиторий> smart-traffic-light
cd smart-traffic-light
# либо rsync/scp из ноутбука:
# scp -r smart-traffic-light pi@<ip>:/home/pi/
```

### Шаг 5. Виртуальное окружение и зависимости для RPi

Самый простой путь — скрипт установки:

```bash
cd ~/smart-traffic-light
chmod +x scripts/install_raspberry_pi.sh
./scripts/install_raspberry_pi.sh
```

Вручную:

```bash
cd ~/smart-traffic-light
# --system-site-packages нужен, чтобы venv видел cv2 из apt
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# рантайм TFLite — один из вариантов:
pip install tflite-runtime || pip install ai-edge-litert
# если оба не встали: pip install tensorflow
```

Проверка:
```bash
python -c "import cv2, numpy, yaml; print('OK', cv2.__version__)"
python scripts/selftest.py
```

### Шаг 6. Проверьте модель и тестовое видео

Как на ноутбуке: `models/yolov8n_int8.tflite` уже в репозитории.
При отсутствии — `python scripts/get_yolov8n_tflite.py`.

### Шаг 7. Тест на видео без камеры

```bash
python main.py --config config.yaml
```
GPIO перейдёт в **REAL-режим** (pigpio или RPi.GPIO); в логе будет строка
`GPIO-бэкенд: pigpio` (или `rpi`). Без подключённых светодиодов визуальной
проверки не будет — чтобы проверить железо, соберите схему (см.
`HARDWARE_WIRING.md`) и запустите `python scripts/selftest.py --gpio`.

### Шаг 8. Переключаем в БОЕВОЙ режим (реальная камера)

Отредактируйте `config.yaml`:
```yaml
mode: live
camera_source: 0        # USB-камера /dev/video0
show_video: false       # на реальном объекте окно не нужно
```
Запуск:
```bash
python main.py --config config.yaml
```

**USB-камера** проще всего. **CSI-камера** (пи-кабель) — см. раздел 6.

### Шаг 9. Автозапуск при загрузке (systemd)

Создайте `/etc/systemd/system/smarttraffic.service`:
```ini
[Unit]
Description=Smart Traffic Light MVP
After=network-online.target pigpiod.service
Wants=network-online.target

[Service]
User=pi
WorkingDirectory=/home/pi/smart-traffic-light
ExecStart=/home/pi/smart-traffic-light/.venv/bin/python main.py --config config.yaml --no-window
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now smarttraffic
# логи:
journalctl -u smarttraffic -f
```

---

## 5. Депенденсы по платформам (коротко)

| Платформа | Быстрый вариант | Рекомендуемый |
|---|---|---|
| **Windows ноутбук** | `pip install -r requirements-laptop.txt` | Full TF + OpenCV GUI |
| **Linux/macOS ноут** | `pip install -r requirements-laptop.txt` | Full TF + OpenCV GUI |
| **Raspberry Pi (ARM)** | `pip install -r requirements.txt`, затем `pip install tflite-runtime` | `tflite-runtime` (или `ai-edge-litert`) |

`requirements.txt` содержит только базовые зависимости (PyYAML, numpy, Flask).
Рантайм TFLite ставится отдельно — `detector.py` сам выбирает
`tflite-runtime` → `ai-edge-litert` → `tensorflow.lite`.

---

## 6. Камеры: CSI и USB

- **USB:** `camera_source: 0` — самый простой вариант.
- **CSI (пи-шлейф):** на Raspberry Pi OS (Bookworm) нужен libcamera:
  ```bash
  sudo apt install -y libcamera-apps python3-libcamera python3-picamera2
  ```
  В `config.yaml` используется отдельный ключ `camera_pipeline`:
  ```yaml
  camera_source: 0
  camera_pipeline: "libcamerasrc ! video/x-raw,width=1280,height=720,framerate=30/1 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1"
  ```
  Проверьте, что OpenCV собран с GStreamer:
  `python -c "import cv2; print(cv2.getBuildInformation())" | grep -i gstreamer`.
  Если GStreamer нет — проще использовать USB-камеру.

---

## 7. Модель ИИ: что за вероятность и как свою поставить

Пакет работает с **YOLOv8n в формате TFLite (640×640)**. Модель в репозитории
`models/yolov8n_int8.tflite` обучена на COCO (80 классов) — детектор
мапит их в 7 доменных классов (легковой, автобус, грузовик, мото, вело,
пешеход). Для спецтранспорта (`emergency_vehicle`) со стандартной COCO-моделью
класс не появляется — его надо дообучить (пункт «обучение» в техдокументации).

Скрипт `scripts/get_yolov8n_tflite.py` поддерживает и конвертацию из
`.pt`-весов ultralytics: `--weights yolov8n.pt --calib-video sample.mp4`.

---

## 8. Быстрый тест реле/светодиодов (отдельно от программы)

```bash
cd smart-traffic-light
python - <<'PY'
import yaml, time
from gpio_controller import RelayController
cfg = yaml.safe_load(open("config.yaml"))
g = RelayController(cfg)
print("Backend:", g.backend)
for pair in [({"A":"GREEN","B":"RED"}, 2),
             ({"A":"YELLOW","B":"RED"}, 1),
             ({"A":"RED","B":"GREEN"}, 2)]:
    g.apply_outputs(pair[0]); time.sleep(pair[1])
g.cleanup()
print("OK — сигналы переключаются")
PY
```
Ожидаемый результат: зелёный A → жёлтый A → зелёный B.

---

## 9. Отказоустойчивость (что делает система)

| Сбой | Реакция |
|---|---|
| Модель не найдена | Mock-детектор (демо продолжает) |
| Видео закончилось | Зацикливание (тест-режим) |
| pigpiod не запущен | Авто: RPi.GPIO → MOCK |
| Камера «зависла» | Переоткрытие источника |
| Ctrl+C / ESC | Гашение сигналов, корректный cleanup |
| Ошибка в кадре | Логирование, цикл продолжается |

---

## 10. Устранение неполадок (FAQ)

| Симптом | Причина/решение |
|---|---|
| «Модуль не найден: cv2» | postavte opencv: `pip install opencv-python-headless` |
| «No module named yaml» | `pip install PyYAML` |
| Модель грузится медленно | На RPi используйте `tflite-runtime`, не полный TF |
| Нет окна на сервере | `show_video: false` |
| Светодиоды не загораются | Проверьте `relay_active_low`, питание модуля 5V, джемпер JD-VCC |
| pip не находит tflite-runtime на ПК | На ПК поставьте `tensorflow` |
