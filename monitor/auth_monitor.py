"""
Модуль непрерывного мониторинга аутентификации.

Основной цикл:
1. Собирает события клавиатуры/мыши в реальном времени
2. Каждые N секунд извлекает признаки из накопленных событий
3. Прогоняет через модель → получает anomaly score
4. Передаёт score в AlertManager для принятия решения
5. AlertManager выполняет действие (лог / предупреждение / блокировка)
"""

import time
import threading
import logging
from typing import Callable, Dict, List, Optional

from collector.keyboard_collector import KeyboardCollector
from collector.mouse_collector import MouseCollector
from features.feature_pipeline import FeaturePipeline
from model.predictor import Predictor

logger = logging.getLogger(__name__)


class AuthMonitor:
    """Непрерывный мониторинг аутентификации."""

    def __init__(
        self,
        predictor: Predictor,
        check_interval: float = 30.0,
        window_size: float = 30.0,
        on_check: Optional[Callable] = None,
    ):
        """
        Args:
            predictor: обученный предиктор
            check_interval: интервал проверки (секунды)
            window_size: размер окна для извлечения признаков
            on_check: колбэк после каждой проверки, получает dict с результатом
        """
        self._predictor = predictor
        self._check_interval = check_interval
        self._window_size = window_size
        self._on_check = on_check

        self._keyboard = KeyboardCollector()
        self._mouse = MouseCollector()
        self._pipeline = FeaturePipeline(window_size=window_size)

        self._running = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Буфер событий для анализа
        self._event_buffer: List[Dict] = []
        self._buffer_lock = threading.Lock()

        # История проверок
        self._check_history: List[Dict] = []
        self._total_checks = 0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def check_history(self) -> List[Dict]:
        """История последних проверок."""
        return list(self._check_history)

    @property
    def last_result(self) -> Optional[Dict]:
        """Результат последней проверки."""
        return self._check_history[-1] if self._check_history else None

    def start(self):
        """Запускает мониторинг."""
        if self._running:
            logger.warning("Мониторинг уже запущен")
            return

        # Запускаем коллекторы с колбэками для заполнения буфера
        self._keyboard = KeyboardCollector(on_event=self._buffer_event)
        self._mouse = MouseCollector(on_event=self._buffer_event)

        self._keyboard.start()
        self._mouse.start()

        # Запускаем поток мониторинга
        self._running = True
        self._stop_event.clear()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
            name="CBA-MonitorThread",
        )
        self._monitor_thread.start()

        logger.info(
            f"Мониторинг запущен (интервал: {self._check_interval}с, "
            f"окно: {self._window_size}с)"
        )

    def stop(self):
        """Останавливает мониторинг."""
        if not self._running:
            return

        self._running = False
        self._stop_event.set()

        self._keyboard.stop()
        self._mouse.stop()

        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=5.0)

        logger.info(
            f"Мониторинг остановлен. Проверок выполнено: {self._total_checks}"
        )

    def _buffer_event(self, event: Dict):
        """Добавляет событие в буфер (вызывается из коллекторов)."""
        with self._buffer_lock:
            self._event_buffer.append(event)

            # Ограничиваем размер буфера — храним только последние N секунд
            cutoff = time.time() - self._window_size * 2
            self._event_buffer = [
                e for e in self._event_buffer
                if e["timestamp"] > cutoff
            ]

    def _monitor_loop(self):
        """Основной цикл мониторинга."""
        # Ждём первый интервал чтобы накопить данные
        logger.info(
            f"Ожидание {self._check_interval}с для накопления данных..."
        )

        while not self._stop_event.wait(timeout=self._check_interval):
            if not self._running:
                break

            try:
                result = self._perform_check()
                if result:
                    self._check_history.append(result)
                    # Храним последние 100 проверок
                    if len(self._check_history) > 100:
                        self._check_history.pop(0)

                    if self._on_check:
                        self._on_check(result)

            except Exception as e:
                logger.error(f"Ошибка проверки: {e}")

    def _perform_check(self) -> Optional[Dict]:
        """Выполняет одну проверку аутентификации."""
        # Забираем текущие события из буфера
        with self._buffer_lock:
            events = list(self._event_buffer)

        if len(events) < 10:
            logger.debug("Недостаточно событий для проверки")
            return None

        # Подсчёт событий по устройствам
        kb_events = sum(1 for e in events if e.get("device") == "keyboard")
        ms_events = sum(1 for e in events if e.get("device") == "mouse")

        # Если оба нули — пробуем по event_type
        if kb_events == 0 and ms_events == 0:
            for e in events:
                et = e.get("event_type", "")
                if et in ("key_down", "key_up"):
                    kb_events += 1
                elif et in ("move", "click", "scroll"):
                    ms_events += 1

        # Извлекаем признаки
        features = self._pipeline.extract_features_realtime(events)
        if features is None:
            logger.debug("Не удалось извлечь признаки")
            return None

        # Предсказание
        prediction = self._predictor.predict(features)

        self._total_checks += 1

        result = {
            "check_number": self._total_checks,
            "timestamp": time.time(),
            "n_events": len(events),
            "keyboard_events": kb_events,
            "mouse_events": ms_events,
            **prediction,
        }

        logger.info(
            f"Проверка #{self._total_checks}: "
            f"score={prediction['anomaly_score']:.3f} "
            f"smoothed={prediction['anomaly_score_smoothed']:.3f} "
            f"[{prediction['label'].upper()}] "
            f"KB:{kb_events} MS:{ms_events}"
        )

        return result
