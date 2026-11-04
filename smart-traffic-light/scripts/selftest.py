#!/usr/bin/env python3
"""selftest.py — самопроверка «Умного светофора» без камеры и без GPIO.

Что проверяется:
  1. Юнит-тесты логики (координаты детектора, разделение A/B, FSM).
  2. Быстрая симуляция FSM на ускоренном времени: видно, как фазы
     переключаются по спросу, gap-out, max-green и fairness.
  3. (необязательно) Реальный детектор на первых кадрах test_video.mp4:
     есть ли объекты в обеих фазах.
  4. (необязательно) GPIO: какой бэкенд выбран и зажигаются ли сигналы.

Запуск из каталога smart-traffic-light:

    python scripts/selftest.py                # тесты + FSM-симуляция
    python scripts/selftest.py --video        # + проверка на видео
    python scripts/selftest.py --gpio         # + мигание реле/светодиодов
    python scripts/selftest.py --video --gpio # всё сразу (демо на Raspberry Pi)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import unittest

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from decision_engine import TrafficFSM  # noqa: E402


def load_config():
    path = os.path.join(ROOT, "config.yaml")
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def run_unit_tests() -> bool:
    print("\n=== 1. Юнит-тесты логики ===")
    suite = unittest.defaultTestLoader.discover(os.path.join(ROOT, "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


def run_fsm_simulation(config) -> bool:
    """Ускоренная симуляция: 1 тик = 1 секунда, без ожидания реального времени."""
    print("\n=== 2. Симуляция FSM (ускоренное время) ===")
    fsm = TrafficFSM(config)
    # Короткие тайминги, чтобы демонстрация заняла пару секунд
    fsm.min_green = 3000
    fsm.max_green = 15000
    fsm.amber = 1000
    fsm.all_red = 1000
    fsm.max_red_wait = 20000
    fsm.crowd_delta_ratio = 1.15
    fsm.demand_smoothing = 1.0

    scenarios = [
        # (секунды, объекты A, объекты B)
        (0, {"passenger_car": 1}, {"passenger_car": 3}),   # B перевешивает
        (4, {"passenger_car": 1}, {"passenger_car": 3}),
        (6, {"passenger_car": 1}, {"passenger_car": 3}),   # после min_green -> B
        (8, {}, {"passenger_car": 2}),                     # A пуста
        (12, {"bus": 1}, {"passenger_car": 1}),            # автобус = 35 чел -> A
        (18, {"passenger_car": 2}, {}),                    # B пуста -> A держим
        (25, {"passenger_car": 1}, {"passenger_car": 1}),  # умеренный спрос
    ]

    prev = fsm.state
    transitions = 0
    ok = True
    for t_sec, a, b in scenarios:
        now = t_sec * 1000
        result = fsm.update(a, b, now)
        if fsm.state != prev:
            transitions += 1
            print(f"  t={t_sec:>2} c: {prev:>10} -> {fsm.state:<10} "
                  f"reason={result['reason']:<20} "
                  f"PT-A={result['demand_a']:.1f} PT-B={result['demand_b']:.1f}")
            prev = fsm.state
        else:
            print(f"  t={t_sec:>2} c: {fsm.state:<10} "
                  f"reason={result['reason']:<20} "
                  f"PT-A={result['demand_a']:.1f} PT-B={result['demand_b']:.1f}")
        # проверяем инвариант: на каждой фазе ровно один допустимый цвет
        for phase in ("A", "B"):
            color = fsm.outputs.get(phase)
            if color not in ("RED", "YELLOW", "GREEN"):
                print(f"  ОШИБКА: на фазе {phase} недопустимый цвет {color!r}")
                ok = False

    if transitions < 3:
        print(f"  ОШИБКА: ожидалось минимум 3 перехода фаз, получено {transitions}")
        ok = False
    print(f"  Итог: state={fsm.state}, phase={fsm.current_phase}, "
          f"outputs={fsm.outputs}, transitions={transitions}")
    return ok


def run_video_check(config) -> bool:
    print("\n=== 3. Проверка детектора на видео ===")
    import cv2
    from detector import MockDetector, TFLiteDetector

    video = os.path.join(ROOT, config.get("video_path", "test_video.mp4"))
    if not os.path.exists(video):
        print(f"  ПРОПУСК: нет файла {video}")
        return True

    if str(config.get("detector_mode", "auto")).lower() == "mock":
        detector = MockDetector(config)
        name = "Mock (detector_mode=mock)"
    else:
        try:
            detector = TFLiteDetector(config)
            name = "TFLite"
        except Exception as exc:
            print(f"  TFLite недоступен ({exc}) — использую MockDetector")
            detector = MockDetector(config)
            name = "Mock"

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"  ОШИБКА: не открыть видео {video}")
        return False

    split = float(config.get("phase_split_fraction", 0.5))
    axis = str(config.get("phase_split_axis", "vertical"))
    deadband = float(config.get("phase_deadband", 0.01))
    frames = 0
    frames_a = frames_b = 0
    total_a = total_b = 0
    t0 = time.monotonic()
    while frames < 120:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        batch = detector.infer(frame)
        ca, cb = batch.get_phase_counters(split, axis=axis, deadband=deadband)
        if sum(ca.values()):
            frames_a += 1
            total_a += sum(ca.values())
        if sum(cb.values()):
            frames_b += 1
            total_b += sum(cb.values())
    cap.release()
    dur = max(time.monotonic() - t0, 1e-6)
    print(f"  Детектор: {name}; кадров: {frames} за {dur:.1f} c "
          f"({frames / dur:.1f} fps)")
    print(f"  Фаза A: объектов={total_a}, кадров с объектами={frames_a}")
    print(f"  Фаза B: объектов={total_b}, кадров с объектами={frames_b}")

    if frames_a == 0 and frames_b == 0:
        print("  ОШИБКА: детектор не нашёл ни одного объекта")
        return False
    if frames_a == 0 or frames_b == 0:
        print("  ВНИМАНИЕ: спрос только в одной фазе — проверьте границу/камеру")
    else:
        print("  OK: объекты есть в обеих фазах A и B")
    return True


def run_gpio_check(config) -> bool:
    print("\n=== 4. Проверка GPIO / реле ===")
    from gpio_controller import RelayController

    gpio = RelayController(config)
    print(f"  Бэкенд GPIO: {gpio.backend}")
    if gpio.backend == "mock":
        print("  ВНИМАНИЕ: это MOCK-эмуляция (не Raspberry Pi или нет pigpiod).")
        print("  На Pi выполните: sudo systemctl enable --now pigpiod")
    try:
        for phase, color in (("A", "GREEN"), ("A", "YELLOW"),
                             ("B", "GREEN"), ("B", "YELLOW")):
            print(f"  Включаю {phase}/{color} ...")
            # Ровно один цвет на фазу: второй светофор всегда красный.
            outputs = {"A": "RED", "B": "RED"}
            outputs[phase] = color
            gpio.apply_outputs(outputs)
            time.sleep(0.7)
        gpio.apply_outputs({"A": "RED", "B": "RED"})
        time.sleep(0.3)
        print("  OK: сигналы переключены (визуально проверьте светодиоды)")
        return True
    finally:
        gpio.cleanup()


def main():
    parser = argparse.ArgumentParser(description="Самопроверка «Умного светофора»")
    parser.add_argument("--video", action="store_true", help="проверить детектор на видео")
    parser.add_argument("--gpio", action="store_true", help="мигнуть реле/светодиодами")
    args = parser.parse_args()

    config = load_config()
    results = {
        "unit": run_unit_tests(),
        "fsm": run_fsm_simulation(config),
    }
    if args.video:
        results["video"] = run_video_check(config)
    if args.gpio:
        results["gpio"] = run_gpio_check(config)

    print("\n=== ИТОГ ===")
    for name, ok in results.items():
        print(f"  {name:<8}: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
