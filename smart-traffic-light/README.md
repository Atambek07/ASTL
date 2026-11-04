# «Умный светофор» — MVP v1.0 (Raspberry Pi 4)

**Динамическое управление фазами светофорного объекта по метрике
Person-Throughput (PT) — «люди/час», а не машины.**

Техническое описание и руководство пользователя — `USER_GUIDE.md`.
Схема подключения — `HARDWARE_WIRING.md`.

> **Полная инструкция по Raspberry Pi 4 Model B** (что купить, как соединить,
> как залить, как показать): **[RASPBERRY_PI_4_DEPLOY.md](RASPBERRY_PI_4_DEPLOY.md)**.

## Что в пакете

```
smart-traffic-light/
├── config.yaml                   # настройки (модель, видео, тайминги, пины GPIO)
├── detector.py                   # CV: TFLite + OpenCV (NCHW/NHWC, letterbox, NMS)
├── decision_engine.py            # адаптивный FSM: PT, gap-out, max-green, fairness, EV
├── gpio_controller.py            # реле: pigpio → RPi.GPIO → MOCK
├── pipeline.py                   # поток обработки кадров (для веб-интерфейса)
├── webapp.py                     # веб-интерфейс (Flask): видео, схема, настройки
├── webapp_log.py                 # буфер журнала событий для веб-интерфейса
├── templates/index.html          # страница веб-интерфейса
├── main.py                       # главный цикл (консольное окно OpenCV)
├── requirements.txt              # базовые зависимости (RPi и ноутбук)
├── requirements-laptop.txt       # для ноутбука (отладка)
├── HARDWARE_WIRING.md            # схема подключения реле/светодиодов
├── RASPBERRY_PI_4_DEPLOY.md      # ПОЛНАЯ инструкция по Raspberry Pi 4
├── USER_GUIDE.md                 # руководство пользователя
├── deploy/smart-traffic-light.service  # автозапуск systemd
├── tests/test_system.py          # автотесты (координаты, фазы A/B, FSM)
└── scripts/
    ├── get_yolov8n_tflite.py     # загрузка/конвертация модели
    ├── install_raspberry_pi.sh   # установка «одной командой»
    ├── selftest.py               # самопроверка без камеры и GPIO
    ├── make_synthetic_video.py   # генерация тестового видео
    └── sample_frames.py          # нарезка кадров
```

> **Уже в комплекте:** модель `models/yolov8n_int8.tflite`. Тестовое видео
> `test_video.mp4` большое и в Git не хранится — скопируйте его отдельно.
> Для проверки конвейера без реального видео можно сгенерировать
> `python scripts/make_synthetic_video.py` и включить `detector_mode: mock`
> (синтетические объекты COCO-модель может не распознать).

---

## Быстрый старт

### Вариант A — Ноутбук (Linux / macOS / Windows)

```bash
cd smart-traffic-light
python3 -m venv .venv && source .venv/bin/activate
# Windows (PowerShell):  python -m venv .venv; .\.venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements-laptop.txt

python main.py --config config.yaml
```

Откроется окно с детекциями и метриками PT-A / PT-B (переходы фаз в логе).
GPIO автоматически уйдёт в MOCK-эмуляцию. Выход — `ESC` / `Ctrl+C`.

### Вариант Б — Raspberry Pi (с реле и светодиодами)

```bash
# 1) проект
cd ~ && git clone https://github.com/Atambek07/ASTL.git
cd ASTL/smart-traffic-light

# 2) установка одной командой (apt + venv + TFLite + selftest)
chmod +x scripts/install_raspberry_pi.sh
./scripts/install_raspberry_pi.sh

# 3) тест без камеры
source .venv/bin/activate
python scripts/selftest.py
python scripts/selftest.py --gpio      # если собрано железо

# 4) боевой режим — в config.yaml: mode: live, camera_source: 0
python webapp.py --config config.yaml --host 0.0.0.0 --port 5000
# открыть: http://<IP-Pi>:5000
```

Схема подключения — в `HARDWARE_WIRING.md`. Полная пошаговая инструкция
по сборке, заливке, автозапуску и демонстрации — в
**[RASPBERRY_PI_4_DEPLOY.md](RASPBERRY_PI_4_DEPLOY.md)**.

---

## Почему фазы A/B теперь работают правильно

В первой версии было две ошибки:

1. **Координаты TFLite.** YOLOv8n отдаёт рамки, нормированные в `0..1`,
   а код считал их пикселями `0..640`. Все объекты «схлопывались» в левый
   верхний угол и попадали в фазу A — фаза B никогда не получала спрос.
   Теперь формат определяется автоматически (`detector.postprocess_yolov8`).
2. **Таймер FSM.** `state_since_ms` стартовал с `0`, поэтому на первом же
   кадре `min_green` был «уже отработан». Теперь таймеры стартуют с первого
   кадра, а решение принимается по сглаженному PT с учётом gap-out,
   max-green, fairness и приоритета спецтранспорта.

Дополнительно добавлены «мёртвая зона» у границы фаз, горизонтальная
ориентация границы, EMA-сглаживание спроса, причина решения (`reason`) в API
и веб-интерфейсе, автотесты и скрипт самопроверки.

---

## Как это работает (3 шага)

1. **detector.py** — детектирует классы (легковой, автобус, пешеход, …)
   через TFLite-модель YOLOv8n (640×640), рисует bounding boxes.
2. **decision_engine.py** — считает `PT = Σ(count × occupancy)` для каждой фазы
   (автобус «весит» 35 человек vs 1.2 у легкового) и конечным автоматом
   решает, какой фазе дать зелёный (минимальный/максимальный зелёный,
   жёлтый, очистка перекрёстка, приоритет спецтранспорта).
3. **gpio_controller.py** — включает нужные светодиоды через реле.

---

## Требования к модели

- Формат: **TFLite** (`.tflite`), вход **640×640**.
- Поддерживаются NCHW `[1,3,640,640]` и NHWC `[1,640,640,3]`,
  float32, int8 и uint8. Код определяет формат входа и нормированные/
  пиксельные координаты выхода автоматически.
- Скачивание готовой модели:
  ```bash
  python scripts/get_yolov8n_tflite.py
  # или конвертация из ultralytics-весов:
  python scripts/get_yolov8n_tflite.py --weights yolov8n.pt --calib-video sample.mp4
  ```
- Нет модели — включится **MockDetector** (синтетические объекты, демо без ИИ).
  Принудительно: `detector_mode: mock` в `config.yaml`.

---

## Веб-интерфейс (браузер)

Основной способ работы — **веб-интерфейс** (`webapp.py`). Он показывает видео
с камеры, схему перекрёстка и позволяет настраивать систему вживую.

```bash
python webapp.py --config config.yaml --port 5000
# откройте в браузере:  http://localhost:5000
```

Возможности интерфейса:
- 📹 **Видео** — прямой поток с камеры/файла с рамками детекций и границей фаз.
- 🚦 **Схема перекрёстка** — адаптивная схема: фазы A/B с реальным состоянием
  светофоров (красный/жёлтый/зелёный), спросом и очередями.
- 🛠 **Настройка камеры вживую**:
  - *Граница фаз A/B* — сдвиг вертикальной границы между фазами;
  - *Компенсация наклона камеры* — поворот кадра, если камера стоит «криво»
    (светофоры/подходы не попадают в нужные зоны);
  - **Видео из интернета** — вставьте ссылку на онлайн-стрим (HTTP-MJPEG,
    RTSP `rtsp://…`, HLS `…/playlist.m3u8`) и кнопка «Смотреть» покажет его
    в окне видео. Кнопка «Локальная камера» вернёт обычный источник.

Калибровку можно проводить прямо на «живой» картинке без перезапуска.

HTTP API: `GET /api/state` (состояние FSM), `GET/POST /api/settings`
(граница/ось/поворот/рамки), `GET /api/log` (журнал событий),
`POST /api/reset` (сброс FSM), `GET/POST /api/stream`
(переключение на интернет-стрим и обратно).

## Лицензия/статус
MVP v1.0 для стендовой отладки. Боевое внедрение — только после согласования
с владельцем светофорного объекта и ГИБДД (см. техдокументацию, глава 7).
