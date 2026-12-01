"""
CBA Monitor — модуль непрерывного мониторинга.

Основные компоненты:
  - AuthMonitor: цикл проверки аутентификации
  - AlertManager: оповещения и реагирование
"""

from .auth_monitor import AuthMonitor
from .alert_manager import AlertManager

__all__ = ["AuthMonitor", "AlertManager"]
