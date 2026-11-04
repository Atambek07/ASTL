"""Диагностика: распределение детекций по фазам A/B + переходы FSM на видео.

Запуск из каталога smart-traffic-light:

    python scripts/diagnose_phases.py                    # 300 кадров
    python scripts/diagnose_phases.py test_video.mp4 900 # файл и число кадров

Печатает:
  * сколько объектов попало в A и B;
  * были ли кадры, где спрос есть только в одной фазе;
  * все переходы FSM с причиной решения (demand_switch, gap_out, ...).
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import yaml

from detector import MockDetector, TFLiteDetector
from decision_engine import TrafficFSM


def main(video_path="test_video.mp4", max_frames=300):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = yaml.safe_load(open(os.path.join(root, "config.yaml"), encoding="utf-8"))

    if not os.path.isabs(video_path):
        candidate = os.path.join(root, video_path)
        if os.path.exists(candidate):
            video_path = candidate

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"НЕ удалось открыть видео: {video_path}")
        return 1

    if str(cfg.get("detector_mode", "auto")).lower() == "mock":
        det = MockDetector(cfg)
        source_name = "Mock (detector_mode=mock)"
    else:
        try:
            det = TFLiteDetector(cfg)
            source_name = "TFLite"
        except Exception as exc:
            print(f"TFLite недоступен ({exc}) -> MockDetector")
            det = MockDetector(cfg)
            source_name = "Mock"

    fsm = TrafficFSM(cfg)
    split = float(cfg.get("phase_split_fraction", 0.5))
    axis = str(cfg.get("phase_split_axis", "vertical"))
    deadband = float(cfg.get("phase_deadband", 0.01))
    max_frames = int(max_frames)

    print(f"детектор={source_name}, split={split}, axis={axis}, "
          f"deadband={deadband}, max_frames={max_frames}")

    total_a = total_b = 0
    frames_with_a = frames_with_b = 0
    only_a = only_b = 0
    n = 0
    transitions = []
    prev_state = fsm.state
    t0 = time.monotonic()

    while n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        batch = det.infer(frame)
        ca, cb = batch.get_phase_counters(split, axis=axis, deadband=deadband)
        qa, qb = sum(ca.values()), sum(cb.values())
        if qa:
            total_a += qa
            frames_with_a += 1
        if qb:
            total_b += qb
            frames_with_b += 1
        if qa and not qb:
            only_a += 1
        if qb and not qa:
            only_b += 1

        # Для диагностики используем ускоренное время: 1 кадр = 100 мс
        # (10 «секунд» видео на 100 кадров). Так переходы FSM видны быстро,
        # даже если реальный инференс идёт 16 fps.
        now_ms = n * 100
        res = fsm.update(ca, cb, now_ms)
        if fsm.state != prev_state:
            transitions.append(
                (prev_state, fsm.state, res.get("reason"), qa, qb)
            )
            prev_state = fsm.state

    cap.release()
    dur = max(time.monotonic() - t0, 1e-6)
    print(f"\nкадров обработано: {n} за {dur:.1f}s ({n / dur:.1f} fps)")
    print(f"Фаза A: всего объектов={total_a}, кадров с объектами={frames_with_a}")
    print(f"Фаза B: всего объектов={total_b}, кадров с объектами={frames_with_b}")
    print(f"Кадров только A: {only_a}, только B: {only_b}")
    print(f"Финальное состояние FSM: {fsm.state}, current_phase={fsm.current_phase}")

    print(f"\nПереходы FSM ({len(transitions)}):")
    for old, new, reason, qa, qb in transitions:
        print(f"  {old:>10} -> {new:<10} | reason={reason:<20} "
              f"| queue A={qa} B={qb}")

    if frames_with_a == 0 or frames_with_b == 0:
        print("\nВНИМАНИЕ: спрос только в одной фазе. Проверьте phase_split_fraction,")
        print("phase_split_axis и положение камеры (граница должна делить подходы).")
        return 2
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(main(*args))
