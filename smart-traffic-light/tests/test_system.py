"""Автотесты «Умного светофора»: детектор (координаты) + фазы A/B + FSM.

Запуск из каталога smart-traffic-light:

    python -m unittest discover -s tests -v

Тесты не требуют камеры, GPIO и модели ИИ — проверяется чистая логика.
Именно они фиксируют баги, из-за которых раньше «не работали» фазы A/B:
  * нормированные координаты TFLite (0..1) превращались в пиксели;
  * все объекты попадали в левую половину кадра;
  * FSM не переключался, потому что таймер стартовал от 0.
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

# Разрешаем запуск как из корня проекта, так и из tests/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detector import DetectionBatch, postprocess_yolov8  # noqa: E402
from decision_engine import (  # noqa: E402
    S_ALL_RED, S_AMBER_A, S_AMBER_B, S_GREEN_A, S_GREEN_B, TrafficFSM,
)
from gpio_controller import RelayController  # noqa: E402


def make_batch(items, frame_shape=(100, 200)):
    """items: список (cx, cy, w, h, class_name)."""
    boxes, scores, ids = [], [], []
    for cx, cy, w, h, cls in items:
        boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        scores.append(0.9)
        ids.append(cls)
    return DetectionBatch(
        frame_shape,
        np.array(boxes, dtype=np.float32),
        np.array(scores, dtype=np.float32),
        ids,
        0,
    )


def test_config(**overrides):
    cfg = {
        "occupancy": {
            "pedestrian": 1.0, "passenger_car": 1.2, "bus": 35.0,
            "truck": 1.1, "motorcycle": 1.0, "bicycle": 1.0,
            "emergency_vehicle": 0.0,
        },
        "timings": {
            "min_green": 1000,
            "max_green": 5000,
            "amber": 100,
            "all_red_clearance": 100,
            "max_red_wait": 10000,
            "ev_hold_max": 5000,
        },
        "thresholds": {
            "crowd_delta_ratio": 1.15,
            "min_waiting_to_switch": 2,
            "min_pt_to_switch": 2.0,
            "demand_smoothing": 1.0,   # без сглаживания — детерминированные тесты
            "gap_out_enabled": True,
            "ev_confirm_frames": 1,
        },
    }
    for section, values in overrides.items():
        cfg.setdefault(section, {}).update(values)
    return cfg


class DetectorPostprocessTests(unittest.TestCase):
    def _pred(self, cx, cy, bw, bh, cls_id, conf):
        pred = np.zeros((1, 84, 1), dtype=np.float32)
        pred[0, 0, 0] = cx
        pred[0, 1, 0] = cy
        pred[0, 2, 0] = bw
        pred[0, 3, 0] = bh
        pred[0, 4 + cls_id, 0] = conf
        return pred

    def test_normalized_coordinates_are_scaled(self):
        """Главный баг: выход 0..1 должен стать пикселями 0..640."""
        pred = self._pred(0.25, 0.50, 0.10, 0.20, cls_id=2, conf=0.9)
        boxes, scores, ids = postprocess_yolov8(pred, 0.35, 0.45, img_size=640)
        self.assertEqual(len(boxes), 1)
        # центр (0.25, 0.5) * 640 = (160, 320); размер (64, 128)
        np.testing.assert_allclose(boxes[0], [128, 256, 192, 384], atol=1)
        self.assertEqual(int(ids[0]), 2)

    def test_pixel_coordinates_are_not_scaled_twice(self):
        pred = self._pred(160, 320, 64, 128, cls_id=2, conf=0.9)
        boxes, _, _ = postprocess_yolov8(pred, 0.35, 0.45, img_size=640)
        np.testing.assert_allclose(boxes[0], [128, 256, 192, 384], atol=1)

    def test_nms_removes_duplicate(self):
        pred = np.zeros((1, 84, 2), dtype=np.float32)
        for i in range(2):
            pred[0, :, i] = [0.5, 0.5, 0.1, 0.1, *([0.0] * 80)]
            pred[0, 4 + 2, i] = 0.9
        pred[0, 0, 1] += 0.001   # почти та же рамка
        boxes, _, _ = postprocess_yolov8(pred, 0.35, 0.45, img_size=640)
        self.assertEqual(len(boxes), 1)


class PhaseSplitTests(unittest.TestCase):
    def test_vertical_split_left_right(self):
        batch = make_batch([
            (30, 50, 10, 10, "passenger_car"),    # A
            (170, 50, 10, 10, "bus"),             # B
            (100, 50, 10, 10, "pedestrian"),      # ровно на границе
        ])
        a, b = batch.get_phase_counters(0.5, axis="vertical", deadband=0.01)
        self.assertEqual(dict(a), {"passenger_car": 1})
        self.assertEqual(dict(b), {"bus": 1})

    def test_horizontal_split_top_bottom(self):
        batch = make_batch([
            (100, 20, 10, 10, "passenger_car"),   # A (верх)
            (100, 80, 10, 10, "truck"),           # B (низ)
        ])
        a, b = batch.get_phase_counters(0.5, axis="horizontal", deadband=0.0)
        self.assertEqual(dict(a), {"passenger_car": 1})
        self.assertEqual(dict(b), {"truck": 1})

    def test_deadband_removes_boundary_jitter(self):
        batch = make_batch([
            (99, 50, 2, 2, "passenger_car"),      # в мёртвой зоне
            (101, 50, 2, 2, "passenger_car"),     # в мёртвой зоне
        ])
        a, b = batch.get_phase_counters(0.5, axis="vertical", deadband=0.02)
        self.assertEqual(sum(a.values()) + sum(b.values()), 0)


class GPIOOutputTests(unittest.TestCase):
    def test_apply_outputs_is_break_before_make(self):
        """Сначала гасим все три цвета, только потом включаем нужный."""
        gpio = RelayController.__new__(RelayController)  # без инициализации GPIO
        gpio.pins = {
            "A": {"RED": 17, "YELLOW": 27, "GREEN": 22},
            "B": {"RED": 23, "YELLOW": 24, "GREEN": 25},
        }
        gpio._current = {"A": None, "B": None}
        calls = []
        gpio.set_color = lambda phase, color, on: calls.append((phase, color, on))

        gpio.apply_outputs({"A": "GREEN", "B": "RED"})

        self.assertEqual(calls[:4], [
            ("A", "RED", False),
            ("A", "YELLOW", False),
            ("A", "GREEN", False),
            ("A", "GREEN", True),
        ])
        self.assertEqual(calls[4:], [
            ("B", "RED", False),
            ("B", "YELLOW", False),
            ("B", "GREEN", False),
            ("B", "RED", True),
        ])

        # Повторное применение того же состояния не должно дёргать реле.
        gpio.apply_outputs({"A": "GREEN", "B": "RED"})
        self.assertEqual(len(calls), 8)


class FSMTests(unittest.TestCase):
    def setUp(self):
        self.fsm = TrafficFSM(test_config())

    @staticmethod
    def cars(n):
        return {"passenger_car": n}

    def step(self, t, a=None, b=None):
        return self.fsm.update(a or {}, b or {}, t)

    def test_min_green_is_respected(self):
        # На первом кадре таймер стартует, а не «уже прошёл»
        self.step(0, self.cars(1), self.cars(3))
        self.assertEqual(self.fsm.state, S_GREEN_A)
        self.step(500, self.cars(1), self.cars(3))
        self.assertEqual(self.fsm.state, S_GREEN_A)
        self.step(1100, self.cars(1), self.cars(3))
        self.assertEqual(self.fsm.state, S_AMBER_A)

    def test_full_cycle_a_to_b_and_back(self):
        self.step(0, self.cars(1), self.cars(3))
        self.step(1100, self.cars(1), self.cars(3))
        self.assertEqual(self.fsm.state, S_AMBER_A)
        self.step(1200, self.cars(1), self.cars(3))   # amber 100 мс
        self.assertEqual(self.fsm.state, S_ALL_RED)
        self.step(1300, self.cars(1), self.cars(3))   # all_red 100 мс
        self.assertEqual(self.fsm.state, S_GREEN_B)
        self.assertEqual(self.fsm.outputs, {"A": "RED", "B": "GREEN"})

    def test_gap_out_switches_to_single_waiting_car(self):
        self.step(0, {}, self.cars(1))
        self.step(1100, {}, self.cars(1))
        self.assertEqual(self.fsm.state, S_AMBER_A)

    def test_does_not_switch_to_empty_phase(self):
        # A загружена, B пуста: на max_green не переключаемся зря
        self.step(0, self.cars(3), {})
        r = self.step(6000, self.cars(3), {})
        self.assertEqual(self.fsm.state, S_GREEN_A)
        self.assertEqual(r["reason"], "max_green_no_demand")

    def test_demand_switch(self):
        # 1 машина против 3 машин: конкурент перевешивает
        self.step(0, self.cars(1), self.cars(3))
        r = self.step(1100, self.cars(1), self.cars(3))
        self.assertEqual(self.fsm.state, S_AMBER_A)
        self.assertEqual(r["reason"], "demand_switch")

    def test_does_not_switch_to_stale_ema_phase(self):
        # B была загружена, но уже опустела. EMA ещё хранит высокий спрос;
        # переключаться на реально пустую фазу нельзя.
        cfg = test_config(thresholds={"demand_smoothing": 0.25})
        fsm = TrafficFSM(cfg)
        fsm.update(self.cars(1), self.cars(8), 0)
        fsm.update(self.cars(1), {}, 500)
        fsm.update(self.cars(1), {}, 800)
        r = fsm.update(self.cars(1), {}, 1100)
        self.assertEqual(fsm.state, S_GREEN_A)
        self.assertNotEqual(r["reason"], "demand_switch")

    def test_max_green_forces_switch(self):
        cfg = test_config(thresholds={"crowd_delta_ratio": 100.0})
        fsm = TrafficFSM(cfg)
        fsm.update(self.cars(3), self.cars(2), 0)
        r = fsm.update(self.cars(3), self.cars(2), 6000)
        self.assertEqual(fsm.state, S_AMBER_A)
        self.assertEqual(r["reason"], "max_green")

    def test_fairness_protects_starving_phase(self):
        cfg = test_config(
            thresholds={"crowd_delta_ratio": 100.0},
            timings={"max_green": 60000, "max_red_wait": 2000},
        )
        fsm = TrafficFSM(cfg)
        fsm.update(self.cars(3), self.cars(1), 0)
        # min_green 1000 прошёл, но ratio 100 не выполнен; ждём fairness 2000 мс
        fsm.update(self.cars(3), self.cars(1), 1100)
        self.assertEqual(fsm.state, S_GREEN_A)
        r = fsm.update(self.cars(3), self.cars(1), 2100)
        self.assertEqual(fsm.state, S_AMBER_A)
        self.assertEqual(r["reason"], "fairness")

    def test_emergency_vehicle_preempts_other_phase(self):
        self.step(0, self.cars(1), {"emergency_vehicle": 1})
        r = self.step(1100, self.cars(1), {"emergency_vehicle": 1})
        self.assertEqual(self.fsm.state, S_AMBER_A)
        self.assertEqual(r["reason"], "ev_preempt")

    def test_emergency_vehicle_holds_current_green(self):
        self.step(0, {"emergency_vehicle": 1}, self.cars(3))
        # max_green ещё не истёк, но EV удерживает зелёный текущей фазы
        r = self.step(3000, {"emergency_vehicle": 1}, self.cars(3))
        self.assertEqual(self.fsm.state, S_GREEN_A)
        self.assertEqual(r["reason"], "ev_hold")

    def test_outputs_never_show_two_colors_on_one_phase(self):
        outputs = [
            (S_GREEN_A, {"A": "GREEN", "B": "RED"}),
            (S_AMBER_A, {"A": "YELLOW", "B": "RED"}),
            (S_GREEN_B, {"A": "RED", "B": "GREEN"}),
            (S_AMBER_B, {"A": "RED", "B": "YELLOW"}),
            (S_ALL_RED, {"A": "RED", "B": "RED"}),
        ]
        for state, expected in outputs:
            self.fsm.state = state
            self.fsm._update_outputs()
            self.assertEqual(self.fsm.outputs, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
