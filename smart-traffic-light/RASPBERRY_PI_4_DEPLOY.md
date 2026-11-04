# Полное руководство: MVP «Умный светофор» на Raspberry Pi 4 Model B

Это пошаговая инструкция «от коробки до демонстрации»: что купить, как
соединить, как залить проект на Raspberry Pi, как запустить и как показать
работающий MVP. Команды рассчитаны на **Raspberry Pi OS Bookworm 64-bit**
(подойдёт и Bullseye); пути и имя пользователя при необходимости замените
на свои.

> **Важно про безопасность.** MVP работает только с низким напряжением
> 3.3–5 В: Raspberry Pi → релейный модуль → светодиоды. Не подключайте
> 220 В и не пытайтесь управлять реальным светофором без согласования и
> сертифицированного контроллера. Это стенд для демонстрации алгоритма.

---

## 0. Что вы получите

```
USB-камера / видеофайл
        │
        ▼
┌─────────────────────┐     ┌──────────────────────┐     ┌─────────────────┐
│  Raspberry Pi 4B    │     │  YOLOv8n (TFLite)    │     │  FSM (Python)   │
│  OpenCV + Python    │────▶│  детекция объектов   │────▶│  решение A/B    │
└─────────────────────┘     └──────────────────────┘     └────────┬────────┘
                                                                  │ GPIO
                                                                  ▼
                                                        ┌─────────────────┐
                                                        │ Реле 5В (6 каналов)
                                                        │ Красный/Жёлтый/Зелёный
                                                        │ для фаз A и B
                                                        └─────────────────┘
```

В браузере на ноутбуке открывается страница `http://<IP-Pi>:5000`:

* живое видео с рамками объектов и границей фаз A/B;
* схема перекрёстка с реальными цветами светофоров;
* PT (Person-Throughput) и очередь по каждой фазе;
* причина последнего решения (`demand_switch`, `gap_out`, `max_green`,
  `fairness`, `ev_preempt`);
* настройка границы фаз, ориентации (вертикальная/горизонтальная),
  поворота кадра и кнопка сброса FSM.

---

## 1. Список покупок (BOM)

### Обязательное

| № | Компонент | Кол-во | Комментарий |
|---|---|---|---|
| 1 | **Raspberry Pi 4 Model B** | 1 | 2 ГБ хватит, 4 ГБ комфортнее |
| 2 | **microSD 32 ГБ** (A1/A2, Class 10) | 1 | лучше Samsung EVO / SanDisk Extreme |
| 3 | **Блок питания 5 В / 3 А USB-C** | 1 | официальный или качественный аналог |
| 4 | **USB-веб-камера 720p/1080p** | 1 | самый простой вариант для MVP |
| 5 | **Релейный модуль 5 В, 4 канала, active-low** | 2 | лучше с JD-VCC; или один 8-канальный |
| 6 | **Светодиоды 5 мм: красный** | 2 | по одному на фазу A и B |
| 7 | **Светодиоды 5 мм: жёлтый** | 2 | по одному на фазу A и B |
| 8 | **Светодиоды 5 мм: зелёный** | 2 | по одному на фазу A и B |
| 9 | **Резисторы 220–330 Ом** | 6 | по одному на каждый светодиод |
| 10 | **Макетная плата + провода DuPont** | 1 набор | «папа-мама» и «мама-мама» |
| 11 | **Кардридер microSD** | 1 | для записи образа |
| 12 | **Корпус / радиатор / вентилятор** | 1 | желательно: Pi 4 греется |

### Для первого запуска (можно взять на время)

| № | Компонент | Комментарий |
|---|---|---|
| 13 | HDMI-монитор, USB-клавиатура, мышь | если не хотите настраивать по SSH |
| 14 | Ethernet-кабель | надёжнее Wi-Fi на демонстрации |
| 15 | Мультиметр | проверить 5 В/GND и полярность светодиодов |

### Опционально

| № | Компонент | Комментарий |
|---|---|---|
| 16 | Raspberry Pi Camera Module v2/v3 + CSI-шлейф | вместо USB-камеры; сложнее в настройке |
| 17 | Отдельный блок питания 5 В для реле | если реле «щёлкают» нестабильно |
| 18 | Кнопка/переключатель | ручной «спецтранспорт» на будущее |

> **Почему 2 релейных модуля по 4 канала?** Нужно 6 независимых каналов:
> 3 цвета × 2 фазы. Можно взять один 8-канальный — логика та же.

---

## 2. Перед сборкой: три правила

1. **Всегда обесточивайте Pi перед монтажом.** Вставляйте/вынимайте провода
   только при выключенном питании.
2. **Общий GND обязателен.** GND Raspberry Pi, GND релейного модуля и GND
   светодиодных цепочек должны быть соединены.
3. **5 В никогда не подаётся на GPIO.** GPIO Raspberry Pi рассчитаны на 3.3 В.
   5 В идёт только на питание реле и на светодиодные цепочки (через резистор).

---

## 3. Схема подключения

### 3.1. GPIO Raspberry Pi 4 (нумерация BCM)

Используются только 6 выходов GPIO. Физические контакты — это номера на
40-контактном разъёме (считаются от угла платы).

| Сигнал | BCM GPIO | Физический контакт | Куда идёт |
|---|---:|---:|---|
| Красный A | **17** | 11 | IN1 модуля 1 |
| Жёлтый A | **27** | 13 | IN2 модуля 1 |
| Зелёный A | **22** | 15 | IN3 модуля 1 |
| Красный B | **23** | 16 | IN1 модуля 2 |
| Жёлтый B | **24** | 18 | IN2 модуля 2 |
| Зелёный B | **25** | 22 | IN3 модуля 2 |
| Питание реле | — | 2/4 (5 В) или 1/17 (3.3 В) | VCC / JD-VCC — см. 3.2 |
| Земля | — | 6 (или 9, 14, 20, 25, 30, 34, 39) | GND модулей и светодиодов |

Эти же номера прописаны в `config.yaml`:

```yaml
gpio:
  pin_red_a: 17
  pin_yellow_a: 27
  pin_green_a: 22
  pin_red_b: 23
  pin_yellow_b: 24
  pin_green_b: 25
  relay_active_low: true
```

### 3.2. Питание релейного модуля

У большинства 4-канальных модулей (SRD-05VDC-SL-C и аналоги) есть контакты:

```
VCC      — питание входной логики (для Pi лучше 3.3 В)
GND      — земля
IN1..IN4 — управляющие входы (active-low, 3.3 В)
JD-VCC   — питание обмоток реле (5 В), если есть отдельный контакт
COM, NO, NC — силовые контакты каждого реле
```

**Вариант 1 — модуль с джемпером JD-VCC (рекомендуется).**
Снимите джемпер. Тогда логика питается от 3.3 В Pi, а обмотки — от 5 В:

```
Raspberry Pi pin 1  (3.3V) ───────────► VCC модуля 1 и модуля 2
Raspberry Pi pin 6  (GND)  ───────────► GND модулей (общий)
Raspberry Pi pin 2  (5V)   ───────────► JD-VCC модулей 1 и 2
Raspberry Pi GPIO17 (pin 11) ─────────► IN1 модуля 1
Raspberry Pi GPIO27 (pin 13) ─────────► IN2 модуля 1
Raspberry Pi GPIO22 (pin 15) ─────────► IN3 модуля 1
Raspberry Pi GPIO23 (pin 16) ─────────► IN1 модуля 2
Raspberry Pi GPIO24 (pin 18) ─────────► IN2 модуля 2
Raspberry Pi GPIO25 (pin 22) ─────────► IN3 модуля 2
```

> Если реле «дребезжат» при срабатывании, запитайте `JD-VCC` от отдельного
> блока 5 В, оставив GND общим. Ток обмоток не должен идти через GPIO.

**Вариант 2 — модуль без JD-VCC.** Подключите `VCC` к 5 В (pin 2/4), `GND` —
к pin 6, входы `IN` — к GPIO 3.3 В. Большинство таких модулей работает, но
проверьте, что при `HIGH` на входе реле **отпускает**. Если не отпускает —
нужен модуль с JD-VCC или 3.3 В-совместимый релейный модуль.

> **Главное:** 5 В никогда не подаётся на GPIO. GPIO только замыкает вход
> `IN` на GND (active-low) или выдаёт 3.3 В (active-high).

### 3.3. Подключение одного светодиода

Реле работает как «выключатель» в цепи светодиода. Используем нормально
разомкнутый контакт **COM–NO**: пока реле выключено, цепь разомкнута и
светодиод не горит. Когда программа включает канал, реле замыкает COM–NO.

```
5V (pin 2 или 4)
   │
   ├── резистор 220–330 Ом
   │
   ├── анод (+) светодиода
   │
   ├── катод (−) светодиода
   │
   └── COM реле
          │
         NO
          │
        GND (pin 6)
```

Соберите **6 одинаковых цепочек**:

| Цепочка | Реле | GPIO (BCM) | Светодиод |
|---|---|---|---|
| Красный A | модуль 1, канал 1 | 17 | красный |
| Жёлтый A | модуль 1, канал 2 | 27 | жёлтый |
| Зелёный A | модуль 1, канал 3 | 22 | зелёный |
| Красный B | модуль 2, канал 1 | 23 | красный |
| Жёлтый B | модуль 2, канал 2 | 24 | жёлтый |
| Зелёный B | модуль 2, канал 3 | 25 | зелёный |

> **Полярность светодиода:** длинная ножка — анод (+), короткая — катод (−).
> Если светодиод не горит, проверьте полярность и номинал резистора.
> Резистор обязателен, иначе светодиод или источник питания могут выйти из строя.

### 3.4. Полная схема (упрощённо)

```
                    Raspberry Pi 4B
                 ┌───────────────────┐
   3.3V (pin 1) ─┤ 3V3 ──► VCC       │
   5V (pin 2) ───┤ 5V  ──► JD-VCC    │
   GND (pin 6) ──┤ GND ──► GND       │
   GPIO17 ───────┤ BCM17 ──► IN1 ────┼──► реле 1 ──► Красный A
   GPIO27 ───────┤ BCM27 ──► IN2 ────┼──► реле 2 ──► Жёлтый A
   GPIO22 ───────┤ BCM22 ──► IN3 ────┼──► реле 3 ──► Зелёный A
   GPIO23 ───────┤ BCM23 ──► IN1 ────┼──► реле 4 ──► Красный B
   GPIO24 ───────┤ BCM24 ──► IN2 ────┼──► реле 5 ──► Жёлтый B
   GPIO25 ───────┤ BCM25 ──► IN3 ────┼──► реле 6 ──► Зелёный B
                 └───────────────────┘
                        │
                VCC / JD-VCC / GND
                        │
                 ┌──────┴──────┐
                 │ Реле модуль │  COM–NO замыкает цепь
                 └─────────────┘
```

> Схема выше — для модуля с JD-VCC (джемпер снят). Для модуля без JD-VCC:
> `VCC` → 5 В, `GND` → GND, входы `IN` → GPIO.

### 3.5. Проверка до запуска программы

1. Выключите Pi.
2. Прозвоните мультиметром:
   * 3.3 В на VCC и 5 В на JD-VCC (для модуля с JD-VCC);
     для модуля без JD-VCC — 5 В на VCC;
   * GND на GND реле;
   * каждый GPIO → соответствующий IN;
   * катод каждого светодиода → COM, NO → GND.
3. Включите Pi. Светодиоды **не должны гореть** (все реле выключены).
4. Если горят — скорее всего, у вас реле **active-high**, а не active-low.
   Это исправляется в `config.yaml`: `relay_active_low: false`.

---

## 4. Подготовка Raspberry Pi

### 4.1. Запись microSD

1. Скачайте **Raspberry Pi Imager**: <https://www.raspberrypi.com/software/>
2. Выберите:
   * OS: **Raspberry Pi OS (64-bit)** — Desktop или Lite;
   * SD-карту.
3. Нажмите «Настройки» (шестерёнка) и задайте:
   * hostname: `trafficpi`;
   * пользователь: `pi`, пароль (запомните);
   * Wi-Fi: SSID и пароль;
   * **включить SSH**;
   * локаль/клавиатуру.
4. Запишите образ и вставьте карту в Pi.

> Desktop-версия удобнее для первой демонстрации: можно открыть браузер
> прямо на Pi. Lite-версия — для работы «в фоне» через SSH.

### 4.2. Первый запуск

Подключите питание, монитор/клавиатуру (или SSH):

```bash
ssh pi@trafficpi.local
# если имя не резолвится — посмотрите IP на роутере и:
ssh pi@192.168.1.XX
```

Обновите систему:

```bash
sudo apt update
sudo apt full-upgrade -y
sudo reboot
```

### 4.3. Проверка камеры

**USB-камера (рекомендуется для MVP):**

```bash
ls -l /dev/video*
v4l2-ctl --list-devices
```

Должно появиться `/dev/video0`. Если нет — проверьте кабель и порт USB.

**CSI-камера (шлейф):**

```bash
libcamera-hello -t 0
```

Если команда не найдена:

```bash
sudo apt install -y libcamera-apps
```

Для CSI-камеры в `config.yaml` понадобится GStreamer-пайплайн (см. раздел 7).

Добавьте пользователя в группу `video` (иначе камера может быть недоступна):

```bash
sudo usermod -aG video $USER
# перезайдите по SSH или перезагрузитесь
```

### 4.4. Демон pigpio

Он даёт стабильные импульсы GPIO без «дрожания»:

```bash
sudo apt install -y pigpio python3-pigpio
sudo systemctl enable --now pigpiod
pigs t
```

Если `pigs t` выдаёт версию — всё хорошо. Если ошибка — проверьте:

```bash
sudo systemctl status pigpiod
```

> Если pigpio не работает, программа автоматически перейдёт на `RPi.GPIO`,
> а вне Raspberry Pi — на MOCK-эмуляцию. Но для реальных реле лучше pigpio.

---

## 5. Копирование проекта на Raspberry Pi

### Вариант A. Через Git (если репозиторий доступен)

```bash
cd ~
git clone https://github.com/Atambek07/ASTL.git
cd ASTL/smart-traffic-light
```

Если репозиторий приватный и настроен SSH-ключ:

```bash
git clone git@github.com:Atambek07/ASTL.git
```

### Вариант B. С ноутбука через scp

На **ноутбуке** (в каталоге, где лежит папка проекта) создайте на Pi
каталог `~/ASTL` и скопируйте проект туда — тогда все команды ниже с
путём `~/ASTL/smart-traffic-light` будут работать без правок:

```bash
ssh pi@trafficpi.local "mkdir -p ~/ASTL"
scp -r smart-traffic-light pi@trafficpi.local:/home/pi/ASTL/
```

Затем на Pi:

```bash
cd ~/ASTL/smart-traffic-light
```

### Важное про тестовое видео

Файл `test_video.mp4` большой и не хранится в Git. Если его нет:

```bash
# скопируйте с ноутбука:
scp test_video.mp4 pi@trafficpi.local:/home/pi/ASTL/smart-traffic-light/
```

или сгенерируйте синтетическое видео прямо на Pi **после установки
зависимостей** (раздел 6, нужен OpenCV):

```bash
cd ~/ASTL/smart-traffic-light
source .venv/bin/activate
python scripts/make_synthetic_video.py
# получится test_video_synth.mp4 — укажите его в config.yaml:
# video_path: "./test_video_synth.mp4"
```

Проверьте, что модель на месте:

```bash
ls -lh models/yolov8n_int8.tflite
```

---

## 6. Установка зависимостей

### Автоматически (рекомендуется)

```bash
cd ~/ASTL/smart-traffic-light
chmod +x scripts/install_raspberry_pi.sh
./scripts/install_raspberry_pi.sh
```

Скрипт поставит системные пакеты, включит `pigpiod`, создаст venv,
установит Python-зависимости и подберёт TFLite-рантайм.

### Вручную

```bash
sudo apt update
sudo apt install -y \
  python3-pip python3-venv python3-opencv \
  pigpio python3-pigpio python3-rpi.gpio \
  libgl1 libopenblas-dev libjpeg-dev v4l-utils

sudo systemctl enable --now pigpiod

cd ~/ASTL/smart-traffic-light
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Рантайм TensorFlow Lite — один из вариантов:
pip install tflite-runtime || pip install ai-edge-litert
# если оба не встали (редко):
# pip install tensorflow
```

> **Почему `--system-site-packages`?** Так venv видит `cv2` из
> `python3-opencv`, установленного через apt. Это экономит время и место
> на Raspberry Pi. Если вы ставите OpenCV через pip, флаг не нужен.

Проверка:

```bash
python -c "import cv2; print('OpenCV', cv2.__version__)"
python -c "import tflite_runtime; print('tflite-runtime OK')"  # или ai_edge_litert
python scripts/selftest.py
```

Ожидаемый результат: `unit: PASS`, `fsm: PASS`.

---

## 7. Настройка `config.yaml`

Откройте файл:

```bash
nano config.yaml
```

### 7.1. Режим с USB-камерой

```yaml
mode: live
camera_source: 0
camera_width: 1280
camera_height: 720
camera_fps: 30
target_fps: 8
detect_every_n: 2
show_video: false
```

* `mode: live` — брать кадры с камеры;
* `camera_source: 0` — `/dev/video0`;
* `detect_every_n: 2` — ИИ работает через кадр, чтобы Pi успевал;
* `show_video: false` — не открывать окно OpenCV (для веб-интерфейса).

### 7.2. Режим с CSI-камерой

```yaml
mode: live
camera_source: 0
camera_pipeline: "libcamerasrc ! video/x-raw,width=1280,height=720,framerate=30/1 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1"
camera_width: 1280
camera_height: 720
target_fps: 8
detect_every_n: 2
show_video: false
```

Проверьте, что OpenCV собран с GStreamer:

```bash
python -c "import cv2; print(cv2.getBuildInformation())" | grep -i gstreamer
```

Если в выводе `GStreamer: NO` — используйте USB-камеру (для MVP это проще).

### 7.3. Режим без камеры (только видеофайл)

Самый надёжный вариант для показа, если камера не настроена:

```yaml
mode: test
video_path: "./test_video.mp4"
video_loop: true
show_video: false
```

Если `test_video.mp4` нет, а показать переключение A/B всё равно нужно,
сгенерируйте `test_video_synth.mp4` (раздел 5) и включите демо-детектор:

```yaml
mode: test
video_path: "./test_video_synth.mp4"
detector_mode: mock
```

> `detector_mode: mock` — это **демонстрация конвейера**, а не проверка
> YOLO: синтетические объекты не обязаны распознаваться COCO-моделью.
> Для реальной детекции используйте `test_video.mp4` или камеру и
> `detector_mode: auto`.

### 7.4. Граница фаз A/B

```yaml
phase_split_fraction: 0.5
phase_split_axis: vertical      # A слева / B справа
phase_deadband: 0.01            # 1% кадра у границы — «мёртвая зона»
```

* если камера стоит так, что фаза A занимает 40% кадра, поставьте `0.4`;
* если дорога идёт сверху вниз, попробуйте `phase_split_axis: horizontal`;
* `phase_deadband` убирает дребезг, когда машина едет по разделительной.

Границу можно двигать «на живую» ползунком в веб-интерфейсе.

### 7.5. Тайминги для демонстрации

Штатные значения:

```yaml
timings:
  min_green: 15000
  max_green: 60000
  amber: 3000
  all_red_clearance: 2500
```

Для быстрого показа можно временно уменьшить:

```yaml
timings:
  min_green: 5000
  max_green: 20000
  amber: 2000
  all_red_clearance: 1000
```

После демонстрации верните штатные значения.

### 7.6. GPIO

Проверьте, что номера совпадают с вашей разводкой (раздел 3.1):

```yaml
gpio:
  pin_red_a: 17
  pin_yellow_a: 27
  pin_green_a: 22
  pin_red_b: 23
  pin_yellow_b: 24
  pin_green_b: 25
  relay_active_low: true
```

Если реле включаются наоборот — `relay_active_low: false`.

---

## 8. Первый запуск и проверка

### 8.1. Быстрая проверка логики (без камеры)

```bash
cd ~/ASTL/smart-traffic-light
source .venv/bin/activate
python scripts/selftest.py
```

Вы увидите 18 зелёных тестов и симуляцию FSM: фазы A/B переключаются по
спросу, gap-out, max-green и fairness.

### 8.2. Проверка светодиодов/реле

```bash
python scripts/selftest.py --gpio
```

На Raspberry Pi с работающим `pigpiod` должно быть:

```
Бэкенд GPIO: pigpio
Включаю A/GREEN ...
Включаю A/YELLOW ...
...
```

Светодиоды мигнут по очереди. Если `Бэкенд GPIO: mock` — программа не видит
GPIO (см. раздел 11).

### 8.3. Проверка детектора на видео

```bash
python scripts/selftest.py --video
```

Ожидаемо: объекты есть и в фазе A, и в фазе B.

### 8.4. Запуск веб-интерфейса

```bash
python webapp.py --config config.yaml --host 0.0.0.0 --port 5000
```

Узнайте IP-адрес Pi:

```bash
hostname -I
```

На ноутбуке откройте:

```
http://<IP-адрес-Pi>:5000
```

На странице должны быть:

* видео с камеры/файла;
* зелёный сигнал одной фазы и красный — другой;
* значения PT-A / PT-B и очереди;
* причина решения (`reason`);
* журнал событий.

### 8.5. Запуск без браузера (окно OpenCV)

Если Pi подключён к монитору:

```bash
python main.py --config config.yaml
```

Выход — `ESC` или `Ctrl+C`.

---

## 9. Автозапуск (systemd)

Чтобы система поднималась после перезагрузки:

```bash
sudo cp deploy/smart-traffic-light.service /etc/systemd/system/
sudo nano /etc/systemd/system/smart-traffic-light.service
```

Проверьте/исправьте:

* `User=pi` — ваш пользователь;
* `WorkingDirectory=/home/pi/ASTL/smart-traffic-light` — реальный путь;
* `ExecStart=.../.venv/bin/python ...` — реальный путь.

Затем:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now smart-traffic-light
sudo systemctl status smart-traffic-light
```

Логи:

```bash
journalctl -u smart-traffic-light -f
```

Остановить/перезапустить:

```bash
sudo systemctl stop smart-traffic-light
sudo systemctl restart smart-traffic-light
```

> Демон `pigpiod` уже включён отдельно (`sudo systemctl enable --now pigpiod`).
> В unit-файле он указан в `After=`/`Wants=`.

---

## 10. Как показать проект (сценарий демонстрации)

### Вариант 1. Полностью программный (без камеры и без железа)

Самый безопасный и предсказуемый показ:

1. В `config.yaml`:
   ```yaml
   mode: test
   video_path: "./test_video.mp4"
   video_loop: true
   show_video: false
   ```
2. Запустите:
   ```bash
   source .venv/bin/activate
   python webapp.py --config config.yaml --host 0.0.0.0 --port 5000
   ```
3. Откройте `http://<IP>:5000`.
4. Покажите:
   * видео с рамками объектов;
   * границу A/B;
   * PT-A и PT-B;
   * как фаза с большим PT получает зелёный;
   * причины решений в журнале.

### Вариант 2. С камерой и светодиодами (полный MVP)

1. Соберите схему (раздел 3), проверьте:
   ```bash
   source .venv/bin/activate
   python scripts/selftest.py --gpio
   ```
2. В `config.yaml`: `mode: live`, `camera_source: 0`.
3. Запустите веб-интерфейс (команда — раздел 8.4).
4. Наведите камеру на «перекрёсток»:
   * слева — машинки/телефон с видео;
   * справа — машинки/телефон с видео.
5. Покажите:
   * фаза A зелёная, B красная;
   * на стороне B появляется больше объектов → через `min_green`
     система переключает зелёный на B (в журнале `demand_switch`);
   * если на B никого нет, A продолжает гореть (`max_green_no_demand`);
   * если A опустела, а на B кто-то есть — `gap_out`;
   * кнопка «Сбросить FSM» возвращает цикл в начало.

### Вариант 3. Быстрый показ «за 3 минуты»

```bash
cd ~/ASTL/smart-traffic-light
source .venv/bin/activate

# 1) логика
python scripts/selftest.py

# 2) железо (если есть)
python scripts/selftest.py --gpio

# 3) видео
python scripts/selftest.py --video

# 4) интерфейс
python webapp.py --config config.yaml --host 0.0.0.0 --port 5000
```

Откройте браузер и покажите живой поток, схему перекрёстка и журнал.

### Что говорить на демонстрации

* «Система считает не машины, а **людей**: автобус весит 35 человек,
  легковая — 1.2».
* «Решение принимает конечный автомат: минимальный зелёный, жёлтый,
  очистка перекрёстка, максимальный зелёный».
* «Если конкурент перевешивает по PT — переключаем; если на текущей стороне
  пусто — gap-out; если фаза долго стоит — fairness».
* «Спецтранспорт подтверждается несколькими кадрами и получает приоритет».
* «Всё работает на Raspberry Pi 4, видео и управление — через браузер».

---

## 11. Диагностика (частые проблемы)

| Симптом | Причина | Что делать |
|---|---|---|
| `ModuleNotFoundError: No module named 'cv2'` | venv создан без системного OpenCV | пересоздайте: `python3 -m venv --system-site-packages .venv` и заново установите зависимости |
| `ImportError: libGL.so.1` | нет библиотеки OpenGL | `sudo apt install -y libgl1` или используйте `opencv-python-headless` |
| `tflite-runtime` не устанавливается | нет wheel под вашу версию Python | `pip install ai-edge-litert` (код поддерживает) или `pip install tensorflow` |
| `Backend: mock` | не Raspberry Pi / не запущен `pigpiod` / нет прав | `sudo systemctl enable --now pigpiod`, `pigs t`, запуск на Pi |
| Реле не щёлкают | нет 5 В/GND, неверные IN, джемпер JD-VCC | проверьте питание и провода, при необходимости внешние 5 В на JD-VCC |
| Светодиоды горят наоборот | реле active-high, а не active-low | `relay_active_low: false` в `config.yaml` |
| Светодиод не горит | полярность, резистор, COM/NO | проверьте анод/катод, резистор 220–330 Ом, COM–NO |
| Камера не найдена | не тот индекс / нет прав / занята | `ls /dev/video*`, `v4l2-ctl --list-devices`, `sudo usermod -aG video $USER`, закройте другие приложения |
| CSI-камера не работает | OpenCV без GStreamer | `libcamera-hello -t 0`; проверьте `cv2.getBuildInformation()`; проще USB-камера |
| Фаза B всегда 0 | граница/ось/мёртвая зона | подвигайте ползунок границы, смените `phase_split_axis`, уменьшите `phase_deadband` |
| Фазы не переключаются | слишком большие `min_green`/`max_green` | для демо уменьшите тайминги (раздел 7.5) |
| Низкий FPS | 640×640 YOLO на Pi 4 | `detect_every_n: 2–3`, `target_fps: 8`, 1280×720, `tflite-runtime`, закройте лишнее |
| Pi перезагружается под нагрузкой | слабый блок питания | 5 В / 3 А, отдельное питание реле, короткий качественный кабель |
| Перегрев | нет охлаждения | радиатор/вентилятор, `vcgencmd measure_temp` |
| Wi-Fi отваливается | слабый сигнал | Ethernet-кабель на демонстрации |

Полезные команды диагностики:

```bash
# температура и троттлинг
vcgencmd measure_temp
vcgencmd get_throttled

# статус pigpio
sudo systemctl status pigpiod
pigs t

# камера
ls -l /dev/video*
v4l2-ctl --list-devices

# состояние API
curl -s http://127.0.0.1:5000/api/state | python3 -m json.tool

# логи веб-сервиса
journalctl -u smart-traffic-light -n 100 --no-pager
```

---

## 12. Безопасность и ограничения MVP

* Только низкое напряжение 3.3–5 В. **Никаких 220 В.**
* Не подавайте 5 В на GPIO — это повредит Pi.
* Общий GND обязателен для реле и светодиодов.
* Релейный модуль коммутирует только светодиодные цепочки, не реальный
  светофор.
* Для реального перекрёстка нужен сертифицированный контроллер, согласование
  с владельцем объекта и ГИБДД; MVP — стенд для демонстрации алгоритма.
* Не оставляйте собранную схему без присмотра на длительное время.

---

## 13. Шпаргалка команд

```bash
# перейти в проект
cd ~/ASTL/smart-traffic-light
source .venv/bin/activate

# самопроверка
python scripts/selftest.py
python scripts/selftest.py --gpio
python scripts/selftest.py --video

# веб-интерфейс
python webapp.py --config config.yaml --host 0.0.0.0 --port 5000
# открыть: http://<IP-Pi>:5000

# окно OpenCV (если есть монитор)
python main.py --config config.yaml

# автозапуск
sudo systemctl enable --now smart-traffic-light
sudo systemctl status smart-traffic-light
journalctl -u smart-traffic-light -f
```

---

## 14. Что проверено в этой версии

Исправлены две причины, из-за которых фазы A/B «не работали»:

1. **Координаты TFLite.** Модель YOLOv8n отдаёт координаты, нормированные
   в 0..1, а код считал их пикселями 0..640. В результате все рамки
   «схлопывались» в левый верхний угол, все объекты попадали в фазу A,
   а фаза B никогда не получала спрос. Теперь формат определяется
   автоматически, и объекты корректно распределяются по обеим фазам.
2. **Таймер FSM.** `state_since_ms` стартовал с нуля, поэтому на первом же
   кадре `min_green` был «уже отработан». Теперь таймеры стартуют с первого
   кадра, а решения принимаются по сглаженному PT с учётом gap-out,
   max-green, fairness и приоритета спецтранспорта.

Дополнительно:

* добавлена «мёртвая зона» у границы фаз — объекты на линии не вызывают
  дребезг;
* добавлена горизонтальная ориентация границы (`phase_split_axis`);
* добавлено сглаживание спроса (EMA);
* добавлена причина решения (`reason`) в API и веб-интерфейс;
* добавлены автотесты (`tests/test_system.py`) и `scripts/selftest.py`;
* добавлен скрипт установки и unit-файл systemd.
