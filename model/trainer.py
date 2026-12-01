"""
Обучение модели Random Forest.

Подход: One-Class Classification через Random Forest.
Обучаемся только на данных легитимного пользователя:
1. Берём признаки пользователя как класс "свой" (label=1)
2. Генерируем синтетические "чужие" данные (label=0) — зашумлённые версии реальных
3. Обучаем Random Forest отличать "своего" от "чужого"

Это позволяет обучиться на данных одного человека без необходимости
собирать данные злоумышленников.
"""

import logging
import time
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


class Trainer:
    """Обучение модели поведенческой аутентификации."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 15,
        random_state: int = 42,
        synthetic_ratio: float = 1.0,
        noise_level: float = 2.0,
    ):
        """
        Args:
            n_estimators: количество деревьев в лесу
            max_depth: максимальная глубина деревьев
            random_state: сид для воспроизводимости
            synthetic_ratio: соотношение синтетических "чужих" к реальным данным
            noise_level: уровень шума для генерации "чужих" (множитель std)
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.synthetic_ratio = synthetic_ratio
        self.noise_level = noise_level

        self._model: Optional[RandomForestClassifier] = None
        self._feature_columns: list = []
        self._train_metrics: Dict = {}
        self._training_time: float = 0.0

    @property
    def model(self) -> Optional[RandomForestClassifier]:
        """Обученная модель."""
        return self._model

    @property
    def is_trained(self) -> bool:
        return self._model is not None

    @property
    def metrics(self) -> Dict:
        """Метрики качества обучения."""
        return self._train_metrics

    @property
    def feature_columns(self) -> list:
        """Список признаков, на которых обучена модель."""
        return self._feature_columns

    def train(self, features_df: pd.DataFrame) -> Dict:
        """
        Обучает модель на данных пользователя.

        Args:
            features_df: DataFrame с признаками (из FeaturePipeline)

        Returns:
            Словарь с метриками качества
        """
        logger.info(f"Начало обучения. Образцов: {len(features_df)}")
        start_time = time.time()

        # 1. Подготовка данных
        meta_cols = {"window_index", "window_start", "window_end"}
        self._feature_columns = [
            c for c in features_df.columns if c not in meta_cols
        ]
        X_real = features_df[self._feature_columns].values.astype(float)

        # Заменяем NaN и inf
        X_real = np.nan_to_num(X_real, nan=0.0, posinf=0.0, neginf=0.0)

        n_real = len(X_real)
        logger.info(f"  Реальных образцов: {n_real}, признаков: {X_real.shape[1]}")

        # 2. Генерация синтетических "чужих" данных
        n_synthetic = max(int(n_real * self.synthetic_ratio), n_real)
        X_synthetic = self._generate_synthetic_data(X_real, n_synthetic)
        logger.info(f"  Синтетических образцов: {n_synthetic}")

        # 3. Формируем обучающую выборку
        X_train = np.vstack([X_real, X_synthetic])
        y_train = np.array([1] * n_real + [0] * n_synthetic)

        # 4. Обучение модели
        self._model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1,
            class_weight="balanced",
        )
        self._model.fit(X_train, y_train)

        self._training_time = time.time() - start_time

        # 5. Оценка качества
        self._train_metrics = self._evaluate(X_train, y_train, X_real)

        logger.info(
            f"  Обучение завершено за {self._training_time:.1f}с. "
            f"Accuracy: {self._train_metrics['accuracy']:.3f}, "
            f"F1: {self._train_metrics['f1']:.3f}"
        )

        return self._train_metrics

    def _generate_synthetic_data(
        self, X_real: np.ndarray, n_samples: int
    ) -> np.ndarray:
        """
        Генерирует синтетические "чужие" данные.

        Стратегия: берём реальные данные и добавляем сильный шум,
        сдвигаем средние, перемешиваем признаки между собой.
        Это имитирует другого человека с другими поведенческими паттернами.
        """
        rng = np.random.RandomState(self.random_state)
        n_features = X_real.shape[1]

        means = np.mean(X_real, axis=0)
        stds = np.std(X_real, axis=0)
        stds[stds == 0] = 1.0  # Избегаем деления на ноль

        synthetic = []

        # Стратегия 1: Сильный гауссов шум (40% данных)
        n1 = n_samples * 4 // 10
        noise = rng.randn(n1, n_features) * stds * self.noise_level
        batch1 = X_real[rng.randint(0, len(X_real), n1)] + noise
        synthetic.append(batch1)

        # Стратегия 2: Сдвиг средних (30% данных)
        n2 = n_samples * 3 // 10
        shift = rng.uniform(-self.noise_level, self.noise_level, (n2, n_features)) * stds
        batch2 = means + shift
        synthetic.append(batch2)

        # Стратегия 3: Случайная перестановка признаков (30% данных)
        n3 = n_samples - n1 - n2
        batch3 = np.zeros((n3, n_features))
        for i in range(n3):
            # Берём случайные значения из разных реальных окон для каждого признака
            for j in range(n_features):
                idx = rng.randint(0, len(X_real))
                batch3[i, j] = X_real[idx, j] + rng.randn() * stds[j] * 0.5
            # Дополнительно перемешиваем часть признаков
            shuffle_idx = rng.choice(n_features, n_features // 3, replace=False)
            batch3[i, shuffle_idx] = rng.permutation(batch3[i, shuffle_idx])
        synthetic.append(batch3)

        return np.vstack(synthetic)

    def _evaluate(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_real: np.ndarray,
    ) -> Dict:
        """Оценивает качество модели."""
        # Предсказания на обучающей выборке
        y_pred = self._model.predict(X_train)

        # Базовые метрики
        metrics = {
            "accuracy": float(accuracy_score(y_train, y_pred)),
            "precision": float(precision_score(y_train, y_pred, zero_division=0)),
            "recall": float(recall_score(y_train, y_pred, zero_division=0)),
            "f1": float(f1_score(y_train, y_pred, zero_division=0)),
            "training_time_sec": round(self._training_time, 2),
            "n_real_samples": int(np.sum(y_train == 1)),
            "n_synthetic_samples": int(np.sum(y_train == 0)),
            "n_features": X_train.shape[1],
            "n_estimators": self.n_estimators,
        }

        # Confusion matrix
        cm = confusion_matrix(y_train, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            # FAR — False Acceptance Rate (чужой принят как свой)
            metrics["far"] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            # FRR — False Rejection Rate (свой отклонён)
            metrics["frr"] = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        else:
            metrics["far"] = 0.0
            metrics["frr"] = 0.0

        # Кросс-валидация (если достаточно данных)
        if len(X_train) >= 10:
            try:
                n_splits = min(5, len(X_train) // 2)
                cv = StratifiedKFold(
                    n_splits=n_splits,
                    shuffle=True,
                    random_state=self.random_state,
                )
                cv_scores = cross_val_score(
                    self._model, X_train, y_train, cv=cv, scoring="f1"
                )
                metrics["cv_f1_mean"] = float(np.mean(cv_scores))
                metrics["cv_f1_std"] = float(np.std(cv_scores))
            except Exception as e:
                logger.warning(f"Кросс-валидация не выполнена: {e}")
                metrics["cv_f1_mean"] = 0.0
                metrics["cv_f1_std"] = 0.0
        else:
            metrics["cv_f1_mean"] = 0.0
            metrics["cv_f1_std"] = 0.0

        # Feature importance (топ-10)
        importances = self._model.feature_importances_
        top_idx = np.argsort(importances)[::-1][:10]
        metrics["top_features"] = [
            {
                "name": self._feature_columns[i],
                "importance": round(float(importances[i]), 4),
            }
            for i in top_idx
        ]

        return metrics

    def get_feature_importance(self) -> pd.DataFrame:
        """Возвращает важность всех признаков как DataFrame."""
        if not self.is_trained:
            raise RuntimeError("Модель не обучена.")

        importances = self._model.feature_importances_
        df = pd.DataFrame({
            "feature": self._feature_columns,
            "importance": importances,
        })
        return df.sort_values("importance", ascending=False).reset_index(drop=True)
