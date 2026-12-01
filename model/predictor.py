"""
Предиктор — вычисляет anomaly score для текущего поведения.

Использует обученную модель Random Forest для определения,
принадлежит ли текущее поведение легитимному пользователю.

anomaly_score:
  0.0 = полное совпадение с профилем (100% свой)
  1.0 = полное несоответствие (100% чужой)
"""

import logging
import numpy as np
from typing import Dict, List, Optional
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)


class Predictor:
    """Предсказание аномальности поведения."""

    def __init__(self, model: RandomForestClassifier, feature_columns: List[str]):
        """
        Args:
            model: обученная модель Random Forest
            feature_columns: список признаков (в том же порядке, что при обучении)
        """
        self._model = model
        self._feature_columns = feature_columns

        # История предсказаний (для сглаживания)
        self._score_history: List[float] = []
        self._max_history: int = 10

    @property
    def feature_columns(self) -> List[str]:
        return self._feature_columns

    @property
    def score_history(self) -> List[float]:
        """История последних anomaly scores."""
        return list(self._score_history)

    def predict(self, features: Dict[str, float]) -> Dict:
        """
        Вычисляет anomaly score для одного вектора признаков.

        Args:
            features: словарь {имя_признака: значение}

        Returns:
            {
                "anomaly_score": float (0.0-1.0),
                "anomaly_score_smoothed": float (сглаженный),
                "is_legitimate": bool,
                "confidence": float,
                "label": str ("normal"/"warning"/"alert"/"critical"),
            }
        """
        # Формируем вектор в правильном порядке
        X = self._features_to_array(features)

        # Вероятности классов [P(чужой), P(свой)]
        proba = self._model.predict_proba(X)[0]

        # anomaly_score = вероятность того, что это НЕ легитимный пользователь
        # Индекс 1 = "свой" (label=1), индекс 0 = "чужой" (label=0)
        classes = list(self._model.classes_)
        if 1 in classes:
            legit_idx = classes.index(1)
            anomaly_score = 1.0 - proba[legit_idx]
        else:
            anomaly_score = 0.5  # Fallback

        anomaly_score = float(np.clip(anomaly_score, 0.0, 1.0))

        # Добавляем в историю и сглаживаем
        self._score_history.append(anomaly_score)
        if len(self._score_history) > self._max_history:
            self._score_history.pop(0)

        smoothed = self._exponential_smoothing(self._score_history)

        # Определяем уровень
        label = self._classify_score(smoothed)
        is_legitimate = label in ("normal", "warning")
        confidence = abs(0.5 - anomaly_score) * 2  # 0=неуверен, 1=уверен

        return {
            "anomaly_score": round(anomaly_score, 4),
            "anomaly_score_smoothed": round(smoothed, 4),
            "is_legitimate": is_legitimate,
            "confidence": round(confidence, 4),
            "label": label,
        }

    def predict_batch(self, features_df) -> List[Dict]:
        """
        Вычисляет anomaly score для DataFrame признаков.

        Args:
            features_df: DataFrame с признаками

        Returns:
            Список результатов предсказания
        """
        results = []
        meta_cols = {"window_index", "window_start", "window_end"}

        for _, row in features_df.iterrows():
            features = {
                col: row[col]
                for col in self._feature_columns
                if col in row.index
            }
            result = self.predict(features)
            results.append(result)

        return results

    def reset_history(self):
        """Сбрасывает историю предсказаний."""
        self._score_history.clear()

    def _features_to_array(self, features: Dict[str, float]) -> np.ndarray:
        """Преобразует словарь признаков в массив numpy в правильном порядке."""
        values = []
        for col in self._feature_columns:
            val = features.get(col, 0.0)
            # Обработка некорректных значений
            if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
                val = 0.0
            values.append(float(val))

        return np.array(values).reshape(1, -1)

    @staticmethod
    def _exponential_smoothing(values: List[float], alpha: float = 0.3) -> float:
        """
        Экспоненциальное сглаживание для уменьшения ложных срабатываний.
        Более свежие значения имеют больший вес.
        """
        if not values:
            return 0.0
        if len(values) == 1:
            return values[0]

        smoothed = values[0]
        for val in values[1:]:
            smoothed = alpha * val + (1 - alpha) * smoothed
        return smoothed

    @staticmethod
    def _classify_score(score: float) -> str:
        """Классифицирует anomaly score по уровням."""
        if score < 0.25:
            return "normal"
        elif score < 0.40:
            return "warning"
        elif score < 0.55:
            return "alert"
        else:
            return "critical"

    def set_thresholds(self, normal: float, warning: float, alert: float):
        """Устанавливает пороги из GUI. Переопределяет _classify_score."""
        def custom_classify(score: float) -> str:
            if score < normal:
                return "normal"
            elif score < warning:
                return "warning"
            elif score < alert:
                return "alert"
            else:
                return "critical"
        self._classify_score = custom_classify
