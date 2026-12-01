"""
Менеджер сессий сбора данных.

Управляет жизненным циклом сессии:
1. Старт записи → запуск коллекторов клавиатуры и мыши
2. Периодический сброс буфера в CSV
3. Остановка записи → финализация файла

Формат CSV:
  timestamp, device, event_type, key_id, duration, x, y, speed, button, pressed, dx, dy
"""

import os
import csv
import time
import threading
import logging
from datetime import datetime
from typing import Optional

from .keyboard_collector import KeyboardCollector
from .mouse_collector import MouseCollector

logger = logging.getLogger(__name__)


class SessionManager:
    """Управление сессиями сбора поведенческих данных."""

    # Заголовки CSV файла
    CSV_HEADERS = [
        "timestamp",
        "device",
        "event_type",
        "key_id",
        "duration",
        "x",
        "y",
        "speed",
        "button",
        "pressed",
        "dx",
        "dy",
    ]

    def __init__(self, data_dir: str, flush_interval: float = 5.0):
        """
        Args:
            data_dir: директория для сохранения CSV файлов
            flush_interval: интервал сброса буфера в файл (секунды)
        """
        self._data_dir = data_dir
        self._flush_interval = flush_interval

        self._keyboard = KeyboardCollector()
        self._mouse = MouseCollector()

        self._session_active = False
        self._session_file: Optional[str] = None
        self._csv_writer = None
        self._csv_file = None
        self._flush_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Метаданные сессии
        self._session_start_time: Optional[float] = None
        self._total_kb_events = 0
        self._total_mouse_events = 0

        os.makedirs(data_dir, exist_ok=True)

    @property
    def is_active(self) -> bool:
        """Активна ли сессия сбора данных."""
        return self._session_active

    @property
    def session_file(self) -> Optional[str]:
        """Путь к текущему файлу сессии."""
        return self._session_file

    @property
    def elapsed_time(self) -> float:
        """Прошедшее время сессии в секундах."""
        if self._session_start_time is None:
            return 0.0
        return time.time() - self._session_start_time

    @property
    def stats(self) -> dict:
        """Статистика текущей сессии."""
        return {
            "active": self._session_active,
            "elapsed_seconds": round(self.elapsed_time, 1),
            "elapsed_formatted": self._format_time(self.elapsed_time),
            "keyboard_events": self._total_kb_events,
            "mouse_events": self._total_mouse_events,
            "total_events": self._total_kb_events + self._total_mouse_events,
            "file": self._session_file,
        }

    def start_session(self, filename: Optional[str] = None) -> str:
        """
        Начинает новую сессию сбора данных.

        Args:
            filename: имя файла (без расширения). Если None — генерируется автоматически.

        Returns:
            Путь к файлу CSV с данными сессии.
        """
        if self._session_active:
            raise RuntimeError("Сессия уже активна. Сначала остановите текущую.")

        # Генерируем имя файла
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"raw_data_{timestamp}"

        filepath = os.path.join(self._data_dir, f"{filename}.csv")
        self._session_file = filepath

        # Открываем CSV файл
        self._csv_file = open(filepath, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(
            self._csv_file,
            fieldnames=self.CSV_HEADERS,
            extrasaction="ignore",
        )
        self._csv_writer.writeheader()

        # Сбрасываем счётчики
        self._total_kb_events = 0
        self._total_mouse_events = 0
        self._session_start_time = time.time()

        # Запускаем коллекторы
        self._keyboard.start()
        self._mouse.start()

        # Запускаем поток сброса буфера
        self._stop_event.clear()
        self._flush_thread = threading.Thread(
            target=self._flush_loop,
            daemon=True,
            name="CBA-FlushThread",
        )
        self._flush_thread.start()

        self._session_active = True
        logger.info(f"Сессия начата: {filepath}")

        return filepath

    def stop_session(self) -> dict:
        """
        Останавливает текущую сессию.

        Returns:
            Статистика завершённой сессии.
        """
        if not self._session_active:
            logger.warning("Нет активной сессии для остановки")
            return self.stats

        self._session_active = False

        # Останавливаем поток сброса
        self._stop_event.set()
        if self._flush_thread and self._flush_thread.is_alive():
            self._flush_thread.join(timeout=3.0)

        # Останавливаем коллекторы
        self._keyboard.stop()
        self._mouse.stop()

        # Финальный сброс оставшихся данных
        self._flush_events()

        # Закрываем файл
        if self._csv_file:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None

        stats = self.stats
        logger.info(
            f"Сессия завершена: {stats['total_events']} событий за "
            f"{stats['elapsed_formatted']}"
        )

        return stats

    def _flush_loop(self):
        """Периодически сбрасывает буферы коллекторов в CSV."""
        while not self._stop_event.wait(timeout=self._flush_interval):
            self._flush_events()

    def _flush_events(self):
        """Сбрасывает накопленные события в CSV файл."""
        if not self._csv_writer:
            return

        # Забираем события из обоих коллекторов
        kb_events = self._keyboard.get_events(clear=True)
        mouse_events = self._mouse.get_events(clear=True)

        # Нормализуем формат событий клавиатуры
        for evt in kb_events:
            evt.setdefault("x", 0)
            evt.setdefault("y", 0)
            evt.setdefault("speed", 0.0)
            evt.setdefault("button", "")
            evt.setdefault("pressed", False)
            evt.setdefault("dx", 0)
            evt.setdefault("dy", 0)

        # Нормализуем формат событий мыши
        for evt in mouse_events:
            evt.setdefault("key_id", "")
            evt.setdefault("duration", 0.0)

        all_events = kb_events + mouse_events
        # Сортируем по времени
        all_events.sort(key=lambda e: e["timestamp"])

        if all_events:
            self._csv_writer.writerows(all_events)
            self._csv_file.flush()

            self._total_kb_events += len(kb_events)
            self._total_mouse_events += len(mouse_events)

            logger.debug(
                f"Сброшено: {len(kb_events)} KB + {len(mouse_events)} mouse"
            )

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Форматирует секунды в MM:SS."""
        minutes = int(seconds) // 60
        secs = int(seconds) % 60
        return f"{minutes:02d}:{secs:02d}"

    @staticmethod
    def list_sessions(data_dir: str) -> list:
        """
        Возвращает список доступных файлов сессий.

        Returns:
            Список словарей с информацией о файлах.
        """
        sessions = []
        if not os.path.exists(data_dir):
            return sessions

        for filename in sorted(os.listdir(data_dir)):
            if filename.startswith("raw_data_") and filename.endswith(".csv"):
                filepath = os.path.join(data_dir, filename)
                stat = os.stat(filepath)

                # Считаем строки (минус заголовок)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        line_count = sum(1 for _ in f) - 1
                except Exception:
                    line_count = 0

                sessions.append({
                    "filename": filename,
                    "filepath": filepath,
                    "size_kb": round(stat.st_size / 1024, 1),
                    "events": max(0, line_count),
                    "created": datetime.fromtimestamp(
                        stat.st_ctime
                    ).strftime("%Y-%m-%d %H:%M:%S"),
                })

        return sessions
