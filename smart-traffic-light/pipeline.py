"""
pipeline.py — поток обработки кадров для веб-интерфейса «Умного светофора»

Запускает источник кадров -> детектор -> FSM -> GPIO в отдельном потоке и
публикует два «общих» ресурса:
  * last_jpeg — последний обработанный кадр в формате JPEG (для MJPEG-стрима);
  * last_info — снимок состояния (FSM, счётчики, спрос, FPS, выходы GPIO);

Веб-сервер (webapp.py) только читает эти ресурсы, поэтому между потоком
обработки и HTTP-запросами нет гонок.

Дополнительно здесь реализованы «живые» настройки калибровки камеры:
  * rotation_angle         — поворот кадра на угол (компенсация наклонной камеры);
  * phase_split_fraction   — вертикальная граница А/В (0..1 от ширины кадра);
которые можно менять прямо из интерфейса без перезапуска.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import Counter

import cv2

from detector import URLVideoSource, draw_frame

logger = logging.getLogger("pipeline")

COLORS_DOMAIN = {
    "pedestrian": "Пешеход",
    "passenger_car": "Легковая",
    "bus": "Автобус",
    "truck": "Грузовик",
    "motorcycle": "Мотоцикл",
    "bicycle": "Велосипед",
    "emergency_vehicle": "Спецтранспорт",
}


class LiveState:
    """Разделяемые между потоком обработки и веб-сервером данные."""

    def __init__(self):
        self.lock = threading.Lock()
        self.last_jpeg: bytes | None = None       # последний кадр (JPEG)
        self.last_info: dict = {}                  # снимок состояния
        self.source_ok: bool = False               # открыт ли источник
        self.error: str | None = None


class Pipeline:
    """Поток обработки кадров. Стартует в фоне при запуске веб-сервера."""

    def __init__(self, config, source, detector, fsm, gpio):
        self.config = config
        self.source = source
        self.local_source = source          # исходный источник (камера/файл)
        self.detector = detector
        self.fsm = fsm
        self.gpio = gpio
        self.state = LiveState()

        self.window_scale = float(config.get("window_scale", 1.0))

        # «Живые» настройки (меняются из веб-интерфейса)
        self.cfg_lock = threading.Lock()
        self.split_fraction = float(config.get("phase_split_fraction", 0.5))
        self.split_axis = str(config.get("phase_split_axis", "vertical")).lower()
        self.deadband = float(config.get("phase_deadband", 0.01))
        self.rotation_angle = float(config.get("camera_rotation_angle", 0.0))
        self.show_boxes = bool(config.get("show_boxes", True))
        self.current_url: str | None = None   # активный интернет-стрим
        # Источники, которые нельзя освобождать, пока поток обработки
        # дочитывает из них кадр. Освобождаются в начале следующей итерации.
        self._retired_sources: list = []

        # Запускать ИИ каждый N-й кадр (на Raspberry Pi 4 помогает держать FPS)
        self.detect_every_n = max(1, int(config.get("detect_every_n", 1) or 1))
        self._frame_i = 0
        self._last_batch = None

        self._stop = threading.Event()
        self._reset_requested = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_count = 0
        self._loop_started = time.monotonic()

    def set_stream(self, url: str) -> bool:
        """Переключает источник на интернет-стрим (url) или обратно на локальный.

        Возвращает True при успехе (в т.ч. при возврате к локальному источнику).
        Смена источника выполняется под cfg_lock. Старый сетевой источник
        освобождается отложенно — в начале следующей итерации _run(), чтобы
        не выдернуть его из-под читающего потока.
        """
        url = (url or "").strip()

        with self.cfg_lock:
            # Старую ссылку (не локальную) НЕ освобождаем здесь: поток
            # обработки мог как раз читать из неё кадр. Откладываем до
            # начала следующей итерации _run().
            if self.source is not self.local_source:
                self._retired_sources.append(self.source)

            if not url:
                # возврат к локальной камере / файлу
                self.source = self.local_source
                self.current_url = None
                self._last_batch = None
                return True

            try:
                new_src = URLVideoSource(url, self.config.get("target_fps", 0))
            except Exception as exc:
                logging.getLogger("pipeline").error("Не удалось открыть стрим %s: %s", url, exc)
                self.source = self.local_source
                self.current_url = None
                return False
            self.source = new_src
            self.current_url = url
            self._last_batch = None
            logging.getLogger("pipeline").info("Переключено на интернет-стрим: %s", url)
            return True

    def get_stream_info(self) -> dict:
        return {"url": self.current_url or ""}

    def request_reset(self):
        """Попросить поток обработки сбросить FSM (безопасно, без гонок)."""
        self._reset_requested.set()

    # ------------------------------------------------------------ настройки
    def set_setting(self, name: str, value):
        """Изменение «живой» настройки из интерфейса (под валидацией)."""
        try:
            with self.cfg_lock:
                if name == "split_fraction":
                    self.split_fraction = max(0.05, min(0.95, float(value)))
                    return True
                if name == "split_axis":
                    axis = str(value).lower()
                    if axis in ("vertical", "horizontal"):
                        self.split_axis = axis
                        return True
                    return False
                if name == "deadband":
                    self.deadband = max(0.0, min(0.2, float(value)))
                    return True
                if name == "rotation":
                    self.rotation_angle = max(-180.0, min(180.0, float(value)))
                    return True
                if name == "show_boxes":
                    if isinstance(value, str):
                        self.show_boxes = value.strip().lower() in (
                            "1", "true", "yes", "on",
                        )
                    else:
                        self.show_boxes = bool(value)
                    return True
        except (TypeError, ValueError) as exc:
            logger.warning("Некорректное значение настройки %s=%r: %s",
                           name, value, exc)
        return False

    def get_settings(self) -> dict:
        with self.cfg_lock:
            return {
                "split_fraction": round(self.split_fraction, 3),
                "split_axis": self.split_axis,
                "deadband": round(self.deadband, 3),
                "rotation": round(self.rotation_angle, 1),
                "show_boxes": self.show_boxes,
            }

    # ------------------------------------------------------------ поворот
    @staticmethod
    def rotate_frame(frame, angle: float):
        """Поворот кадра на угол (град., против часовой) с сохранением размера.

        Для компенсации наклонной камеры. При 0 — возвращает кадр без изменений.
        """
        if not angle:
            return frame
        h, w = frame.shape[:2]
        center = (w / 2, h / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(
            frame, matrix, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    # ------------------------------------------------------------ поток
    def start(self):
        self._thread = threading.Thread(target=self._run, name="pipeline",
                                        daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        with self.cfg_lock:
            retired, self._retired_sources = self._retired_sources, []
            current = self.source
        for old_src in retired + [current]:
            try:
                old_src.release()
            except Exception:
                pass

    def _run(self):
        logger.info("Поток обработки запущен")
        self.state.source_ok = True
        while not self._stop.is_set():
            # Освобождаем источники, отставленные set_stream() на прошлой
            # итерации: текущий кадр из них уже дочитан.
            with self.cfg_lock:
                retired, self._retired_sources = self._retired_sources, []
            for old_src in retired:
                try:
                    old_src.release()
                except Exception:
                    pass

            try:
                # берём ссылку на источник под блокировкой — set_stream() может
                # заменить/освободить источник в любой момент из HTTP-потока
                with self.cfg_lock:
                    source = self.source
                ok, frame = source.read()
                if not ok:
                    self.state.error = "Источник видео недоступен"
                    self.state.source_ok = False
                    time.sleep(0.5)
                    continue
                self.state.error = None

                with self.cfg_lock:
                    split_frac = self.split_fraction
                    split_axis = self.split_axis
                    deadband = self.deadband
                    angle = self.rotation_angle
                    show_boxes = self.show_boxes

                # компенсация наклона камеры (если задан поворот)
                if angle:
                    frame = self.rotate_frame(frame, angle)

                # детекция (на RPi 4 можно запускать каждый N-й кадр и
                # переиспользовать последний результат — см. detect_every_n)
                self._frame_i += 1
                with self.cfg_lock:
                    previous_batch = self._last_batch
                if (self._frame_i % self.detect_every_n == 0
                        or previous_batch is None):
                    batch = self.detector.infer(frame)
                    with self.cfg_lock:
                        self._last_batch = batch
                else:
                    batch = previous_batch

                # разделение на фазы А/В и спрос
                counter_a, counter_b = batch.get_phase_counters(
                    split_frac, axis=split_axis, deadband=deadband
                )

                # сброс FSM по запросу из веб-интерфейса (выполняется в этом же
                # потоке, поэтому нет гонки с update)
                if self._reset_requested.is_set():
                    self._reset_requested.clear()
                    self.fsm.reset()

                # Время — непосредственно перед решением: read() и инференс
                # могут занимать заметное время, таймеры не должны отставать.
                now_ms = int(time.monotonic() * 1000)
                result = self.fsm.update(counter_a, counter_b, now_ms)

                # управление светофором (GPIO)
                self.gpio.apply_outputs(self.fsm.outputs)

                # отрисовка кадра со всеми пояснениями
                canvas = draw_frame(
                    frame, batch,
                    counter_a, counter_b,
                    result["demand_a"], result["demand_b"],
                    self.fsm.state, split_frac, self.fsm.current_phase,
                    show_boxes=show_boxes,
                    split_axis=split_axis,
                    reason=result.get("reason", ""),
                    elapsed_ms=result.get("state_elapsed_ms", 0),
                )

                # масштаб кадра под видео
                if self.window_scale != 1.0:
                    canvas = cv2.resize(
                        canvas,
                        (int(canvas.shape[1] * self.window_scale),
                         int(canvas.shape[0] * self.window_scale)),
                        interpolation=cv2.INTER_AREA,
                    )

                # сжатие в JPEG
                ok_jpg, buf = cv2.imencode(
                    ".jpg", canvas,
                    [cv2.IMWRITE_JPEG_QUALITY, 80],
                )
                self._frame_count += 1

                # снимок состояния для JSON API и схемы перекрёстка
                info = {
                    "mode": self.config.get("mode", "test"),
                    "state": self.fsm.state,
                    "phase": self.fsm.current_phase,
                    "next_phase": result.get("next_phase"),
                    "outputs": dict(self.fsm.outputs),
                    "reason": result.get("reason"),
                    "green_elapsed_ms": result.get("green_elapsed_ms", 0),
                    "state_elapsed_ms": result.get("state_elapsed_ms", 0),
                    "red_wait_a_ms": result.get("red_wait_a_ms", 0),
                    "red_wait_b_ms": result.get("red_wait_b_ms", 0),
                    "demand_a": round(result["demand_a"], 1),
                    "demand_b": round(result["demand_b"], 1),
                    "raw_demand_a": round(result.get("raw_a", 0.0), 1),
                    "raw_demand_b": round(result.get("raw_b", 0.0), 1),
                    "queue_a": sum(counter_a.values()),
                    "queue_b": sum(counter_b.values()),
                    "counters": {
                        "a": {k: v for k, v in counter_a.items()},
                        "b": {k: v for k, v in counter_b.items()},
                    },
                    "detections": len(batch.class_ids),
                    "latency_ms": batch.t_ms,
                    "fps": round(
                        self._frame_count / max(time.monotonic() - self._loop_started, 1e-6), 1
                    ),
                    "settings": self.get_settings(),
                }
                with self.state.lock:
                    if ok_jpg:
                        self.state.last_jpeg = buf.tobytes()
                    self.state.last_info = info
                    self.state.source_ok = True

            except KeyboardInterrupt:
                break
            except Exception as exc:  # не роняем поток — логируем и продолжаем
                logger.exception("Ошибка в потоке обработки: %s", exc)
                self.state.error = str(exc)
                self.state.source_ok = False
                time.sleep(0.5)

        logger.info("Поток обработки остановлен")
