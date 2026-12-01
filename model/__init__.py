"""
CBA Model — модуль машинного обучения.

Основные компоненты:
  - Trainer: обучение Random Forest на данных пользователя
  - Predictor: вычисление anomaly score
  - ProfileManager: сохранение/загрузка профилей
"""

from .trainer import Trainer
from .predictor import Predictor
from .profile_manager import ProfileManager

__all__ = ["Trainer", "Predictor", "ProfileManager"]
