"""
Модуль сбора данных мыши.

Перехватывает события движения, кликов и прокрутки:
- timestamp
- event_type (move / click / scroll)
- x, y (координаты)
- button (для кликов)
- dx, dy (для прокрутки)
- speed (мгновенная скорость для движения)
"""

import time
import math
import threading
import logging
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class MouseCollector:
    """Сборщик данных мыши."""

    # Минимальный интервал между записью событий движения (секунды).
    # Мышь генерирует сотни событий в секунду — нам столько не нужно.
    MOVE_SAMPLE_INTERVAL = 0.02  # ~50 событий/сек

    def __init__(self, on_event: Optional[Callable] = None):
        """
        Args:
            on_event: колбэк при каждом событии.
        """
        self._on_event = on_event
        self._listener = None
        self._running = False
        self._lock = threading.Lock()

        # Буфер событий
        self._events: list = []

        # Для расчёта скорости
        self._last_x: Optional[float] = None
        self._last_y: Optional[float] = None
        self._last_move_time: float = 0.0

        # Статистика
        self._total_events = 0

    def start(self):
        """Запускает перехват мыши."""
        if self._running:
            logger.warning("MouseCollector уже запущен")
            return

        try:
            from pynput import mouse

            self._listener = mouse.Listener(
                on_move=self._on_move,
                on_click=self._on_click,
                on_scroll=self._on_scroll,
            )
            self._listener.daemon = True
            self._listener.start()
            self._running = True
            logger.info("MouseCollector запущен (pynput)")

        except ImportError:
            logger.error("pynput не установлен: pip install pynput")
            raise
        except Exception as e:
            logger.error(f"Ошибка запуска MouseCollector: {e}")
            raise

    def stop(self):
        """Останавливает перехват мыши."""
        if not self._running:
            return

        self._running = False
        if self._listener:
            self._listener.stop()
            self._listener = None

        self._last_x = None
        self._last_y = None
        logger.info(
            f"MouseCollector остановлен. Всего событий: {self._total_events}"
        )

    @property
    def is_running(self) -> bool:
        return self._running

    def get_events(self, clear: bool = True) -> list:
        """Возвращает накопленные события."""
        with self._lock:
            events = list(self._events)
            if clear:
                self._events.clear()
        return events

    def _on_move(self, x: int, y: int):
        """Обработчик движения мыши."""
        if not self._running:
            return

        timestamp = time.time()

        # Ограничиваем частоту записи движений
        if (timestamp - self._last_move_time) < self.MOVE_SAMPLE_INTERVAL:
            return

        # Вычисляем мгновенную скорость
        speed = 0.0
        if self._last_x is not None and self._last_y is not None:
            dt = timestamp - self._last_move_time
            if dt > 0:
                dx = x - self._last_x
                dy = y - self._last_y
                distance = math.sqrt(dx * dx + dy * dy)
                speed = distance / dt  # пикселей в секунду

        self._last_x = x
        self._last_y = y
        self._last_move_time = timestamp

        event = {
            "timestamp": timestamp,
            "device": "mouse",
            "event_type": "move",
            "x": x,
            "y": y,
            "speed": round(speed, 2),
            "button": "",
            "pressed": False,
            "dx": 0,
            "dy": 0,
        }

        with self._lock:
            self._events.append(event)
            self._total_events += 1

        if self._on_event:
            self._on_event(event)

    def _on_click(self, x: int, y: int, button, pressed: bool):
        """Обработчик кликов мыши."""
        if not self._running:
            return

        timestamp = time.time()

        event = {
            "timestamp": timestamp,
            "device": "mouse",
            "event_type": "click",
            "x": x,
            "y": y,
            "speed": 0.0,
            "button": button.name if hasattr(button, "name") else str(button),
            "pressed": pressed,
            "dx": 0,
            "dy": 0,
        }

        with self._lock:
            self._events.append(event)
            self._total_events += 1

        if self._on_event:
            self._on_event(event)

    def _on_scroll(self, x: int, y: int, dx: int, dy: int):
        """Обработчик прокрутки."""
        if not self._running:
            return

        timestamp = time.time()

        event = {
            "timestamp": timestamp,
            "device": "mouse",
            "event_type": "scroll",
            "x": x,
            "y": y,
            "speed": 0.0,
            "button": "",
            "pressed": False,
            "dx": dx,
            "dy": dy,
        }

        with self._lock:
            self._events.append(event)
            self._total_events += 1

        if self._on_event:
            self._on_event(event)
