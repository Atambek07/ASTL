"""
decision_engine.py — адаптивный конечный автомат (FSM) «Умного светофора».

Реализует метрику Person-Throughput (PT) из технической документации:

    PT_фазы = Σ (count_class * occupancy_class) + Σ пешеходов

Двухфазный FSM для стендового MVP (фазы A и B):

    GREEN_A -> AMBER_A -> ALL_RED -> GREEN_B -> AMBER_B -> ALL_RED -> ...

Что изменено относительно первой версии (почему фазы A/B «не работали»):

  1. Таймер зелёного стартует в момент ПЕРВОГО кадра, а не от 0. Раньше
     `state_since_ms = 0`, поэтому на первом же кадре «прошло» всё время
     с момента загрузки ОС, и min_green был уже отработан.
  2. Спрос сглаживается EMA (exponential moving average). Одиночный
     «мигающий» детект больше не переключает фазу.
  3. Решение принимается не только по «PT конкурента > PT текущей», но и:
       * gap-out — на текущей стороне никого нет, а на другой есть спрос;
       * max-green — конкурент ждёт слишком долго;
       * fairness — фаза не получала зелёный дольше max_red_wait;
       * EV-preempt — подтверждённый спецтранспорт на другой стороне.
  4. Есть «мёртвая зона» и защита от переключения на пустую фазу:
     если на другой стороне никого нет, зелёный не переключается зря.
  5. Причина каждого решения пишется в лог и отдаётся в API
     (`reason`), поэтому поведение системы можно объяснить на демо.

FSM не управляет «напрямую» железом: он только формирует `outputs`
({"A": "GREEN"|"YELLOW"|"RED", "B": ...}), а RelayController применяет их.
"""
from __future__ import annotations

import logging
import time
from collections import Counter

logger = logging.getLogger("decision")

# Состояния конечного автомата
S_GREEN_A = "GREEN_A"
S_AMBER_A = "AMBER_A"
S_GREEN_B = "GREEN_B"
S_AMBER_B = "AMBER_B"
S_ALL_RED = "ALL_RED"

GREEN_STATES = (S_GREEN_A, S_GREEN_B)


class TrafficFSM:
    """Конечный автомат адаптивного управления фазами светофорного объекта."""

    def __init__(self, config):
        self.config = config
        timings = config.get("timings", {})
        th = config.get("thresholds", {})

        # --- безопасные тайминги (мс) ---
        self.min_green = int(timings.get("min_green", 15000))
        self.max_green = int(timings.get("max_green", 60000))
        self.amber = int(timings.get("amber", 3000))
        self.all_red = int(timings.get("all_red_clearance", 2500))
        self.max_red_wait = int(timings.get("max_red_wait", 90000))
        self.ev_hold_max = int(timings.get("ev_hold_max", 30000))

        # --- пороги принятия решений ---
        self.crowd_delta_ratio = float(th.get("crowd_delta_ratio", 1.15))
        self.min_waiting_to_switch = int(th.get("min_waiting_to_switch", 2))
        self.min_pt_to_switch = float(th.get("min_pt_to_switch", 2.0))
        self.ev_confirm_frames = max(1, int(th.get("ev_confirm_frames", 3)))
        self.gap_out_enabled = bool(th.get("gap_out_enabled", True))

        # Сглаживание спроса: 0.0 — не сглаживать, 1.0 — брать только новый кадр.
        # 0.25 означает, что новый кадр даёт 25% веса, история — 75%.
        self.demand_smoothing = max(
            0.01, min(1.0, float(th.get("demand_smoothing", 0.25)))
        )

        self.occupancy = config.get("occupancy", {})

        # --- состояние FSM ---
        self.state = S_GREEN_A
        self.current_phase = "A"       # фаза, которой дан зелёный (или последняя)
        self.next_phase = "B"          # кто получит зелёный после ALL_RED
        self.state_since_ms: int | None = None
        self.green_since_ms: int | None = None
        self.outputs = {"A": "RED", "B": "RED"}
        self.last_reason = "init"
        self.last_decision_ms = 0

        # Сглаженный PT по фазам
        self._smoothed = {"A": 0.0, "B": 0.0}
        self._smoothed_ready = False

        # Когда фаза последний раз потеряла зелёный (для fairness / max_red_wait)
        self._red_since = {"A": 0, "B": 0}

        # Подтверждение спецтранспорта по кадрам
        self._ev_streak = {"A": 0, "B": 0}
        self._ev_announced = {"A": False, "B": False}
        self._ev_hold_started_ms: int | None = None

        logger.info(
            "FSM инициализирован: min_green=%d мс, max_green=%d мс, amber=%d мс, "
            "all_red=%d мс, ratio=%.2f, smoothing=%.2f",
            self.min_green, self.max_green, self.amber, self.all_red,
            self.crowd_delta_ratio, self.demand_smoothing,
        )

    # ------------------------------------------------------------------ helpers
    def _pt(self, counter: Counter) -> float:
        """Person-Throughput: приведение числа объектов к числу людей."""
        return float(sum(
            count * self.occupancy.get(cls, 1.0)
            for cls, count in counter.items()
        ))

    @staticmethod
    def _queue_size(counter: Counter) -> int:
        """Общее число объектов в очереди (для порога min_waiting_to_switch)."""
        return int(sum(counter.values()))

    @staticmethod
    def _ev_present(counter: Counter) -> bool:
        return counter.get("emergency_vehicle", 0) > 0

    def _start_clock(self, now_ms: int):
        """Первый вызов update(): запускаем все таймеры от текущего момента."""
        self.state_since_ms = now_ms
        self.green_since_ms = now_ms
        self._red_since = {"A": now_ms, "B": now_ms}

    def _elapsed(self, since_ms: int | None, now_ms: int) -> int:
        if since_ms is None:
            return 0
        return max(0, int(now_ms - since_ms))

    # ------------------------------------------------------------------ core
    def update(self, counter_a: Counter, counter_b: Counter, now_ms: int):
        """Единый шаг FSM.

        Аргументы:
            counter_a, counter_b — Counter'ы объектов по доменным классам
                                    для фаз A и B (из detector).
            now_ms                — монотонные миллисекунды (time.monotonic()*1000).

        Возвращает:
            dict с полями:
                events     — список событий текущего шага;
                demand_a,
                demand_b   — сглаженный PT фаз (float);
                raw_a,
                raw_b      — «сырой» PT текущего кадра;
                queue_a,
                queue_b    — число объектов в очередях;
                reason     — причина последнего решения;
                phase      — текущая фаза;
                state      — состояние FSM.
        """
        if self.state_since_ms is None:
            self._start_clock(now_ms)

        raw_a = self._pt(counter_a)
        raw_b = self._pt(counter_b)
        queue_a = self._queue_size(counter_a)
        queue_b = self._queue_size(counter_b)

        # --- EMA-сглаживание спроса ---
        if not self._smoothed_ready:
            self._smoothed = {"A": raw_a, "B": raw_b}
            self._smoothed_ready = True
        else:
            a = self.demand_smoothing
            self._smoothed["A"] = a * raw_a + (1.0 - a) * self._smoothed["A"]
            self._smoothed["B"] = a * raw_b + (1.0 - a) * self._smoothed["B"]

        demand_a = self._smoothed["A"]
        demand_b = self._smoothed["B"]

        events: list[str] = []
        reason = self.last_reason

        # ------------------------------------------------- 1) Спецтранспорт
        ev_a = self._ev_present(counter_a)
        ev_b = self._ev_present(counter_b)
        for phase, present in (("A", ev_a), ("B", ev_b)):
            if present:
                self._ev_streak[phase] += 1
                if (self._ev_streak[phase] >= self.ev_confirm_frames
                        and not self._ev_announced[phase]):
                    self._ev_announced[phase] = True
                    events.append(f"EMERGENCY_VEHICLE_{phase}")
                    logger.warning("Подтверждён спецтранспорт в фазе %s", phase)
            else:
                self._ev_streak[phase] = 0
                self._ev_announced[phase] = False

        ev_confirmed_a = self._ev_streak["A"] >= self.ev_confirm_frames
        ev_confirmed_b = self._ev_streak["B"] >= self.ev_confirm_frames
        ev_phase = "A" if ev_confirmed_a else ("B" if ev_confirmed_b else None)

        # ------------------------------------------------- 2) Основной FSM
        if self.state in GREEN_STATES:
            reason = self._tick_green(
                counter_a, counter_b, demand_a, demand_b,
                queue_a, queue_b, ev_phase, now_ms, events,
            )
        elif self.state == S_AMBER_A:
            if self._elapsed(self.state_since_ms, now_ms) >= self.amber:
                self._set_state(S_ALL_RED, now_ms, events)
                reason = "amber_done"
        elif self.state == S_AMBER_B:
            if self._elapsed(self.state_since_ms, now_ms) >= self.amber:
                self._set_state(S_ALL_RED, now_ms, events)
                reason = "amber_done"
        elif self.state == S_ALL_RED:
            if self._elapsed(self.state_since_ms, now_ms) >= self.all_red:
                # Если спецтранспорт ждёт на другой стороне — открываем её.
                if ev_phase is not None and ev_phase != self.current_phase:
                    self.next_phase = ev_phase
                self._open_green(self.next_phase, now_ms, events)
                reason = "all_red_done"

        if reason != self.last_reason:
            self.last_reason = reason
            self.last_decision_ms = now_ms

        self._update_outputs()
        return {
            "events": events,
            "demand_a": demand_a,
            "demand_b": demand_b,
            "raw_a": raw_a,
            "raw_b": raw_b,
            "queue_a": queue_a,
            "queue_b": queue_b,
            "reason": reason,
            "phase": self.current_phase,
            "next_phase": self.next_phase,
            "state": self.state,
            "state_elapsed_ms": self._elapsed(self.state_since_ms, now_ms),
            "green_elapsed_ms": self._elapsed(self.green_since_ms, now_ms),
            "red_wait_a_ms": self._red_wait("A", now_ms),
            "red_wait_b_ms": self._red_wait("B", now_ms),
        }

    # ------------------------------------------------------------------ internal
    def _tick_green(self, counter_a, counter_b, demand_a, demand_b,
                    queue_a, queue_b, ev_phase, now_ms, events) -> str:
        """Логика решения во время зелёной фазы: продлить или переключить."""
        current = self.current_phase
        elapsed = self._elapsed(self.green_since_ms, now_ms)

        if current == "A":
            own_demand, other_demand = demand_a, demand_b
            own_queue, other_queue = queue_a, queue_b
            other_phase = "B"
            amber_state = S_AMBER_A
            other_counter = counter_b
        else:
            own_demand, other_demand = demand_b, demand_a
            own_queue, other_queue = queue_b, queue_a
            other_phase = "A"
            amber_state = S_AMBER_B
            other_counter = counter_a

        # --- спецтранспорт на текущей стороне: держим зелёный ---
        if ev_phase == current:
            if self._ev_hold_started_ms is None:
                self._ev_hold_started_ms = now_ms
            hold_for = self._elapsed(self._ev_hold_started_ms, now_ms)
            if hold_for <= self.ev_hold_max:
                return "ev_hold"
        else:
            self._ev_hold_started_ms = None

        # --- минимально-зелёный: раньше не переключаемся ---
        if elapsed < self.min_green:
            return "min_green"

        # --- спецтранспорт на другой стороне: прерываем после min_green ---
        if ev_phase == other_phase:
            self._switch_to(other_phase, "ev_preempt", amber_state, now_ms, events)
            return "ev_preempt"

        other_present = other_queue > 0 or self._ev_present(other_counter)

        # --- на нашей стороне пусто, а на другой есть спрос: gap-out ---
        if own_queue == 0 and other_queue > 0:
            if self.gap_out_enabled:
                self._switch_to(other_phase, "gap_out", amber_state, now_ms, events)
                return "gap_out"

        # --- обе стороны пусты: нет смысла переключаться ---
        if own_queue == 0 and other_queue == 0:
            return "no_demand_hold"

        # --- max_green: конкурент ждёт слишком долго ---
        if elapsed >= self.max_green:
            if other_present:
                self._switch_to(other_phase, "max_green", amber_state, now_ms, events)
                return "max_green"
            return "max_green_no_demand"

        # --- адаптивное правило: конкурент «перевешивает» с запасом ---
        # other_present обязателен: EMA-спрос затухает несколько кадров, и без
        # этой проверки можно было бы переключиться на уже пустую фазу.
        other_is_big = other_present and (
            other_queue >= self.min_waiting_to_switch
            or other_demand >= self.min_pt_to_switch
        )
        if other_is_big and other_demand > own_demand * self.crowd_delta_ratio:
            self._switch_to(other_phase, "demand_switch", amber_state, now_ms, events)
            return "demand_switch"

        # --- справедливость: не даём фазе «голодать» ---
        if other_present and self._red_wait(other_phase, now_ms) >= self.max_red_wait:
            self._switch_to(other_phase, "fairness", amber_state, now_ms, events)
            return "fairness"

        return "extend"

    def _red_wait(self, phase: str, now_ms: int) -> int:
        """Сколько фаза непрерывно стоит в красном (приблизительно)."""
        return self._elapsed(self._red_since.get(phase), now_ms)

    def _switch_to(self, next_phase: str, reason: str, amber_state: str,
                   now_ms: int, events: list[str]):
        """Начать переход: зелёный -> жёлтый -> (ALL_RED) -> другой зелёный."""
        self.next_phase = next_phase
        # Текущая фаза с этого момента больше не зелёная — фиксируем ожидание
        # для фазы, которая уступает (после жёлтого она станет красной).
        self._red_since[self.current_phase] = now_ms
        self._set_state(amber_state, now_ms, events)
        events.append(f"DECISION:{reason}")
        logger.info(
            "Решение: %s (фаза %s -> %s), PT A=%.1f B=%.1f",
            reason, self.current_phase, next_phase,
            self._smoothed["A"], self._smoothed["B"],
        )

    def _open_green(self, phase: str, now_ms: int, events: list[str]):
        """Открыть зелёный для фазы после ALL_RED."""
        self.current_phase = phase
        self.state = S_GREEN_A if phase == "A" else S_GREEN_B
        self.state_since_ms = now_ms
        self.green_since_ms = now_ms
        self._ev_hold_started_ms = None
        events.append(self.state)
        logger.info("Смена фазы -> %s", self.state)

    def _set_state(self, new_state: str, now_ms: int, events: list[str]):
        self.state = new_state
        self.state_since_ms = now_ms
        events.append(new_state)
        logger.info("Переход состояния -> %s", new_state)

    def _update_outputs(self):
        """Отображает состояние FSM на световые комбинации обеих фаз."""
        if self.state == S_GREEN_A:
            self.outputs = {"A": "GREEN", "B": "RED"}
        elif self.state == S_AMBER_A:
            self.outputs = {"A": "YELLOW", "B": "RED"}
        elif self.state == S_GREEN_B:
            self.outputs = {"A": "RED", "B": "GREEN"}
        elif self.state == S_AMBER_B:
            self.outputs = {"A": "RED", "B": "YELLOW"}
        else:  # S_ALL_RED
            self.outputs = {"A": "RED", "B": "RED"}

    # ------------------------------------------------------------------ info
    def snapshot(self, now_ms: int | None = None) -> dict:
        """Снимок внутреннего состояния — для логов, API и диагностики."""
        if now_ms is None:
            now_ms = int(time.monotonic() * 1000)
        return {
            "state": self.state,
            "phase": self.current_phase,
            "next_phase": self.next_phase,
            "outputs": dict(self.outputs),
            "reason": self.last_reason,
            "green_elapsed_ms": self._elapsed(self.green_since_ms, now_ms),
            "state_elapsed_ms": self._elapsed(self.state_since_ms, now_ms),
            "demand_a": round(self._smoothed["A"], 2),
            "demand_b": round(self._smoothed["B"], 2),
            "red_wait_a_ms": self._red_wait("A", now_ms),
            "red_wait_b_ms": self._red_wait("B", now_ms),
        }

    def reset(self):
        """Возврат в начальное состояние (перезапуск пилота)."""
        self.state = S_GREEN_A
        self.current_phase = "A"
        self.next_phase = "B"
        self.state_since_ms = None
        self.green_since_ms = None
        self.outputs = {"A": "RED", "B": "RED"}
        self.last_reason = "reset"
        self.last_decision_ms = 0
        self._smoothed = {"A": 0.0, "B": 0.0}
        self._smoothed_ready = False
        self._red_since = {"A": 0, "B": 0}
        self._ev_streak = {"A": 0, "B": 0}
        self._ev_announced = {"A": False, "B": False}
        self._ev_hold_started_ms = None
        logger.info("FSM сброшен в начальное состояние")
