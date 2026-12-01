"""
CBA Collector — модуль сбора поведенческих данных.

Основные компоненты:
  - KeyboardCollector: перехват событий клавиатуры
  - MouseCollector: перехват событий мыши
  - SessionManager: управление сессиями записи
  - platform_adapter: определение ОС и бэкенда ввода
"""

from .keyboard_collector import KeyboardCollector
from .mouse_collector import MouseCollector
from .session_manager import SessionManager

__all__ = ["KeyboardCollector", "MouseCollector", "SessionManager"]
