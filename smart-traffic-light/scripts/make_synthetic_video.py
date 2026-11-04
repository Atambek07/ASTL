"""Генератор синтетического тестового видео «Умного светофора».

Проблема, которую решает скрипт: скачанное/записанное тестовое видео
может содержать транспорт только в одной части кадра — тогда вторая фаза
(B) никогда не получает спрос и FSM не переключается.

Скрипт детерминированно (seed) рисует перекрёсток сверху, по которому
едут «машины» и идут «пешеходы» в ОБЕИХ половинах кадра, и сохраняет
test_video_synth.mp4 (в .gitignore — генерируется локально).

Запуск из каталога smart-traffic-light:
    ./.venv/bin/python scripts/make_synthetic_video.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

# ----------------------------- параметры ------------------------------------
W, H = 1280, 720          # размер кадра
FPS = 25                  # кадров в секунду
DURATION_S = 60           # длительность ролика
SEED = 42                 # детерминированность
OUT_PATH = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "test_video_synth.mp4")

SPLIT = 0.5               # та же граница фаз, что в config.yaml
SPEED = 3.2               # скорость машин, px/кадр


class Car:
    """Машина, движущаяся вдоль своей полосы (вертикальной или горизонтальной)."""

    def __init__(self, rng, lane, side):
        # side=0 -> левая/верхняя половина (фаза A), side=1 -> правая/нижняя (B)
        self.lane = lane                       # ("v"|"h", x_or_y полосы)
        self.side = side
        w = rng.integers(34, 46)               # поперечный размер
        h = rng.integers(60, 84)               # продольный размер
        self.w, self.h = (w, h) if lane[0] == "v" else (h, w)
        self.vx = self.vy = 0.0
        if lane[0] == "v":                     # вертикальная полоса
            self.x = lane[1] - self.w / 2
            if side == 0:                      # фаза A: едем сверху вниз
                self.y = -self.h
                self.vy = SPEED
            else:                              # фаза B: едем снизу вверх
                self.y = H
                self.vy = -SPEED
        else:                                  # горизонтальная полоса
            self.y = lane[1] - self.h / 2
            if side == 0:                      # фаза A: едем слева направо
                self.x = -self.w
                self.vx = SPEED
            else:                              # фаза B: едем справа налево
                self.x = W
                self.vx = -SPEED
        # стартовая задержка, чтобы машины не шли сплошным потоком
        self.delay = int(rng.integers(0, FPS * 4))

    def step(self, k):
        if k < self.delay:
            return False
        self.x += self.vx
        self.y += self.vy
        # выехала за пределы кадра -> остановить
        return -self.w <= self.x <= W + self.w and -self.h <= self.y <= H + self.h

    def draw(self, canvas):
        x1, y1 = int(self.x), int(self.y)
        cv2.rectangle(canvas, (x1, y1), (x1 + self.w, y1 + self.h),
                      (40, 40, 200), -1)                       # кузов
        cv2.rectangle(canvas, (x1 + 4, y1 + 4),
                      (x1 + self.w - 4, y1 + self.h - 4), (200, 220, 250), -1)
        # фары/фонари — «лицо» машины для детектора
        cv2.circle(canvas, (x1 + 6, y1 + 6), 3, (60, 240, 255), -1)
        cv2.circle(canvas, (x1 + self.w - 6, y1 + 6), 3, (60, 240, 255), -1)


class Pedestrian:
    """Пешеход, идущий по тротуару в своей половине кадра."""

    def __init__(self, rng, side):
        self.side = side
        self.w = self.h = 22
        self.x = rng.integers(40, 240) if side == 0 else rng.integers(W - 240, W - 40)
        self.y = -30
        self.vy = 1.6
        self.delay = int(rng.integers(0, FPS * 6))

    def step(self, k):
        if k < self.delay:
            return False
        self.y += self.vy
        return self.y < H + 30

    def draw(self, canvas):
        x, y = int(self.x), int(self.y)
        cv2.circle(canvas, (x, y), 7, (235, 200, 180), -1)       # голова
        cv2.line(canvas, (x, y + 7), (x, y + 18), (180, 60, 20), 3)   # тело
        cv2.line(canvas, (x - 6, y + 30), (x, y + 18), (30, 30, 30), 2)
        cv2.line(canvas, (x + 6, y + 30), (x, y + 18), (30, 30, 30), 2)


def make_background():
    """Сцена: асфальт, полосы, тротуары, зелень. Перекрёсток в центре."""
    canvas = np.full((H, W, 3), (70, 78, 60), np.uint8)          # газон
    cv2.rectangle(canvas, (100, 0), (W - 100, H), (55, 55, 55), -1)   # дорога В
    cv2.rectangle(canvas, (0, 130), (W, H - 130), (55, 55, 55), -1)   # дорога А
    for x in range(170, W - 100, 70):                                # разметка А
        cv2.line(canvas, (x, 325), (x + 36, 325), (200, 200, 200), 2)
        cv2.line(canvas, (x, 395), (x + 36, 395), (200, 200, 200), 2)
    for y in range(0, H, 70):                                        # разметка B
        cv2.line(canvas, (615, y), (615, min(y + 36, 130)), (200, 200, 200), 2)
        cv2.line(canvas, (665, y), (665, min(y + 36, 130)), (200, 200, 200), 2)
        cv2.line(canvas, (615, max(y, H - 130)), (615, min(y + 36, H)), (200, 200, 200), 2)
        cv2.line(canvas, (665, max(y, H - 130)), (665, min(y + 36, H)), (200, 200, 200), 2)
    cv2.rectangle(canvas, (0, 100), (W, 130), (150, 150, 150), -1)    # тротуары
    cv2.rectangle(canvas, (0, H - 130), (W, H - 100), (150, 150, 150), -1)
    cv2.rectangle(canvas, (100, 130), (130, H - 130), (150, 150, 150), -1)
    cv2.rectangle(canvas, (W - 130, 130), (W - 100, H - 130), (150, 150, 150), -1)
    cv2.line(canvas, (int(W * SPLIT), 0), (int(W * SPLIT), H), (0, 255, 255), 2)
    return canvas


def main():
    rng = np.random.default_rng(SEED)
    lanes_v = [615, 665]          # вертикальные полосы (дорога B)
    lanes_h = [325, 395]          # горизонтальные полосы (дорога A)
    cars, peds = [], []
    # 10 машин на дорогу A (гориз.) и 10 на дорогу B (верт.) — спрос в обеих половинах
    for i in range(10):
        lane = lanes_h[i % 2]
        cars.append(Car(rng, ("h", lane), 0))          # фаза A (лево)
        cars.append(Car(rng, ("v", lanes_v[i % 2]), 1))  # фаза B (право)
    for _ in range(4):
        peds.append(Pedestrian(rng, 0))
        peds.append(Pedestrian(rng, 1))

    writer = cv2.VideoWriter(OUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not writer.isOpened():
        sys.exit("Не удалось создать VideoWriter")
    bg = make_background()
    total = FPS * DURATION_S
    for k in range(total):
        canvas = bg.copy()
        for obj in cars + peds:
            if not obj.step(k):
                continue
            obj.draw(canvas)
        writer.write(canvas)
        if k % (FPS * 10) == 0:
            print(f"  сгенерировано {k // FPS} с из {DURATION_S} с")
    writer.release()
    size_mb = os.path.getsize(OUT_PATH) / 1e6
    print(f"Готово: {OUT_PATH} ({DURATION_S} c, {FPS} к/с, {size_mb:.1f} МБ)")


if __name__ == "__main__":
    main()
