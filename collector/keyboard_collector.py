"""
Модуль сбора данных клавиатуры.

Перехватывает события нажатия/отпускания клавиш и записывает:
- timestamp (время события)
- event_type (key_down / key_up)
- key_code (код клавиши, НЕ символ — для приватности)
- duration (время удержания, только для key_up)
"""

import time
import threading
import logging
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class KeyboardCollector:
    """Сборщик данных клавиатурного ввода."""

    def __init__(self, on_event: Optional[Callable] = None):
        """
        Args:
            on_event: колбэк, вызывается при каждом событии.
                      Принимает dict с данными события.
        """
        self._on_event = on_event
        self._listener = None
        self._running = False
        self._lock = threading.Lock()

        # Словарь для отслеживания нажатых клавиш {key_id: press_timestamp}
        self._pressed_keys: dict = {}

        # Буфер событий
        self._events: list = []

        # Статистика
        self._total_events = 0

    def start(self):
        """Запускает перехват клавиатуры."""
        if self._running:
            logger.warning("KeyboardCollector уже запущен")
            return

        try:
            from pynput import keyboard

            self._listener = keyboard.Listener(
                on_press=self._on_press,
                on_release=self._on_release,
            )
            self._listener.daemon = True
            self._listener.start()
            self._running = True
            logger.info("KeyboardCollector запущен (pynput)")

        except ImportError:
            logger.error("pynput не установлен: pip install pynput")
            raise
        except Exception as e:
            logger.error(f"Ошибка запуска KeyboardCollector: {e}")
            raise

    def stop(self):
        """Останавливает перехват клавиатуры."""
        if not self._running:
            return

        self._running = False
        if self._listener:
            self._listener.stop()
            self._listener = None

        # Очищаем нажатые клавиши
        self._pressed_keys.clear()
        logger.info(
            f"KeyboardCollector остановлен. Всего событий: {self._total_events}"
        )

    @property
    def is_running(self) -> bool:
        return self._running

    def get_events(self, clear: bool = True) -> list:
        """
        Возвращает накопленные события.

        Args:
            clear: очистить буфер после чтения
        """
        with self._lock:
            events = list(self._events)
            if clear:
                self._events.clear()
        return events

    def _get_key_id(self, key) -> str:
        """
        Получает идентификатор клавиши (НЕ символ).
        Для приватности мы не записываем сами символы,
        а только коды/категории клавиш.
        """
        from pynput import keyboard

        if isinstance(key, keyboard.Key):
            # Специальные клавиши: Key.space, Key.enter, Key.shift и т.д.
            return f"special_{key.name}"
        elif isinstance(key, keyboard.KeyCode):
            if key.vk is not None:
                # Виртуальный код клавиши (числовой, без привязки к символу)
                return f"vk_{key.vk}"
            else:
                # Fallback: категория символа (буква/цифра/знак)
                char = key.char
                if char is None:
                    return "unknown"
                if char.isalpha():
                    return "alpha"
                elif char.isdigit():
                    return "digit"
                else:
                    return "punct"
        return "unknown"

    def _on_press(self, key):
        """Обработчик нажатия клавиши."""
        if not self._running:
            return

        timestamp = time.time()
        key_id = self._get_key_id(key)

        # Запоминаем время нажатия для расчёта длительности удержания
        self._pressed_keys[key_id] = timestamp

        event = {
            "timestamp": timestamp,
            "device": "keyboard",
            "event_type": "key_down",
            "key_id": key_id,
            "duration": 0.0,
        }

        with self._lock:
            self._events.append(event)
            self._total_events += 1

        if self._on_event:
            self._on_event(event)

    def _on_release(self, key):
        """Обработчик отпускания клавиши."""
        if not self._running:
            return

        timestamp = time.time()
        key_id = self._get_key_id(key)

        # Вычисляем длительность удержания (dwell time)
        press_time = self._pressed_keys.pop(key_id, None)
        duration = (timestamp - press_time) if press_time else 0.0

        event = {
            "timestamp": timestamp,
            "device": "keyboard",
            "event_type": "key_up",
            "key_id": key_id,
            "duration": duration,
        }

        with self._lock:
            self._events.append(event)
            self._total_events += 1

        if self._on_event:
            self._on_event(event)
