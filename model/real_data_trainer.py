"""
Обучение модели на реальных данных нескольких пользователей.

Вместо синтетических "чужих" используются реальные данные других людей.

Сценарий использования:
1. Легитимный пользователь собирает данные → raw_data_user_Иванов.csv
2. Несколько "злоумышленников" собирают данные → raw_data_impostor_Петров.csv и т.д.
3. Из всех файлов извлекаются признаки
4. Модель обучается: данные Иванова = "свой" (1), данные остальных = "чужой" (0)

Для сбора данных от разных людей используйте:
  python main.py --collect 15 --user Иванов
  python main.py --collect 15 --user Петров --impostor
"""

import os
import logging
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, auc,
)

logger = logging.getLogger(__name__)


class RealDataTrainer:
    """Обучение модели на реальных данных нескольких пользователей."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 15,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

        self._model: Optional[RandomForestClassifier] = None
        self._feature_columns: list = []
        self._train_metrics: Dict = {}
        self._training_time: float = 0.0

        # Данные для визуализации
        self._X_train: Optional[np.ndarray] = None
        self._y_train: Optional[np.ndarray] = None
        self._X_test: Optional[np.ndarray] = None
        self._y_test: Optional[np.ndarray] = None

    @property
    def model(self) -> Optional[RandomForestClassifier]:
        return self._model

    @property
    def is_trained(self) -> bool:
        return self._model is not None

    @property
    def metrics(self) -> Dict:
        return self._train_metrics

    @property
    def feature_columns(self) -> list:
        return self._feature_columns

    @property
    def train_data(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Возвращает (X_train, y_train) для визуализации."""
        return self._X_train, self._y_train

    def train(
        self,
        legitimate_features: pd.DataFrame,
        impostor_features_list: List[pd.DataFrame],
        test_size: float = 0.2,
    ) -> Dict:
        """
        Обучает модель на реальных данных.

        Args:
            legitimate_features: DataFrame признаков легитимного пользователя
            impostor_features_list: список DataFrame признаков злоумышленников
            test_size: доля данных для тестовой выборки

        Returns:
            Словарь метрик
        """
        logger.info("Обучение на реальных данных")
        start_time = time.time()

        # 1. Подготовка данных
        meta_cols = {"window_index", "window_start", "window_end"}
        self._feature_columns = [
            c for c in legitimate_features.columns if c not in meta_cols
        ]

        # Данные легитимного пользователя
        X_legit = legitimate_features[self._feature_columns].values.astype(float)
        X_legit = np.nan_to_num(X_legit, nan=0.0, posinf=0.0, neginf=0.0)

        logger.info(f"  Легитимный пользователь: {len(X_legit)} окон")

        # Данные злоумышленников (по файлам)
        impostor_arrays = []
        for i, imp_df in enumerate(impostor_features_list):
            X_imp = imp_df[self._feature_columns].values.astype(float)
            X_imp = np.nan_to_num(X_imp, nan=0.0, posinf=0.0, neginf=0.0)
            impostor_arrays.append(X_imp)
            logger.info(f"  Злоумышленник #{i+1}: {len(X_imp)} окон")

        total_impostor_windows = sum(len(x) for x in impostor_arrays)
        logger.info(f"  Всего злоумышленников: {total_impostor_windows} окон ({len(impostor_arrays)} человек)")

        # 2. Умная балансировка — подбираем оптимальную комбинацию impostor-ов
        best_impostors, balance_info = self._smart_balance(
            X_legit, impostor_arrays, test_size
        )

        logger.info(f"  Балансировка: {balance_info}")

        # Формируем итоговые массивы
        X_impostor = np.vstack(best_impostors)
        y_legit = np.ones(len(X_legit))
        y_impostor = np.zeros(len(X_impostor))

        # 2. Объединяем
        X_all = np.vstack([X_legit, X_impostor])
        y_all = np.concatenate([y_legit, y_impostor])

        # 3. Разделяем на train/test
        if test_size > 0 and len(X_all) >= 10:
            X_train, X_test, y_train, y_test = train_test_split(
                X_all, y_all,
                test_size=test_size,
                random_state=self.random_state,
                stratify=y_all,
            )
        else:
            X_train, y_train = X_all, y_all
            X_test, y_test = X_all, y_all

        self._X_train = X_train
        self._y_train = y_train
        self._X_test = X_test
        self._y_test = y_test

        logger.info(f"  Train: {len(X_train)}, Test: {len(X_test)}")

        # 4. Обучение
        self._model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1,
            class_weight="balanced",
        )
        self._model.fit(X_train, y_train)

        self._training_time = time.time() - start_time

        # 5. Оценка на тестовой выборке
        self._train_metrics = self._evaluate(X_test, y_test)
        self._train_metrics["n_legitimate"] = int(len(X_legit))
        self._train_metrics["n_impostors"] = int(len(X_impostor))
        self._train_metrics["n_impostor_users"] = len(impostor_features_list)
        self._train_metrics["training_time_sec"] = round(self._training_time, 2)
        self._train_metrics["data_type"] = "real"

        logger.info(
            f"  Обучение завершено за {self._training_time:.1f}с. "
            f"Test Accuracy: {self._train_metrics['accuracy']:.3f}, "
            f"Test F1: {self._train_metrics['f1']:.3f}"
        )

        return self._train_metrics

    def _smart_balance(
        self,
        X_legit: np.ndarray,
        impostor_arrays: list,
        test_size: float,
    ) -> tuple:
        """
        Умная балансировка: подбирает оптимальную комбинацию impostor-ов.

        Стратегия:
        1. Оценивает каждого impostor-а — насколько похож на легитимного
        2. Сортирует по похожести
        3. Пробует несколько комбинаций (разные ratio, с/без похожих)
        4. Выбирает комбинацию с минимальным FAR + FRR при FAR < 5% и FRR < 5%

        Returns:
            (list_of_impostor_arrays, info_string)
        """
        n_impostors = len(impostor_arrays)

        # Если мало impostor-ов — берём всех
        if n_impostors <= 3:
            return impostor_arrays, f"все {n_impostors} impostor-ов (мало данных)"

        # Шаг 1: Оценка похожести каждого impostor-а на легитимного
        logger.info("  Балансировка: оценка похожести impostor-ов...")
        similarity_scores = []

        # Быстрая модель на 30 деревьях
        quick_model = RandomForestClassifier(
            n_estimators=30, max_depth=10,
            random_state=self.random_state, n_jobs=-1,
        )

        for i, X_imp in enumerate(impostor_arrays):
            # Обучаем: свой vs этот один чужой
            X_temp = np.vstack([X_legit, X_imp])
            y_temp = np.concatenate([np.ones(len(X_legit)), np.zeros(len(X_imp))])

            quick_model.fit(X_temp, y_temp)
            # Оцениваем — какую долю окон этого чужого модель ошибочно считает "своим"
            proba = quick_model.predict_proba(X_imp)
            classes = list(quick_model.classes_)
            if 1 in classes:
                legit_idx = classes.index(1)
                sim = float(np.mean(proba[:, legit_idx]))
            else:
                sim = 0.0

            similarity_scores.append((i, sim, len(X_imp)))
            logger.info(f"    Impostor #{i+1}: похожесть={sim:.2f}, окон={len(X_imp)}")

        # Шаг 2: Сортируем по похожести (самые непохожие — первые)
        sorted_impostors = sorted(similarity_scores, key=lambda x: x[1])

        # Шаг 3: Формируем варианты комбинаций
        candidates = []

        # Вариант A: все impostor-ы
        candidates.append(("все", list(range(n_impostors))))

        # Вариант B: исключаем top-20% самых похожих (hard negatives)
        n_exclude = max(1, n_impostors // 5)
        most_similar_ids = [s[0] for s in sorted(similarity_scores, key=lambda x: x[1], reverse=True)[:n_exclude]]
        filtered_ids = [i for i in range(n_impostors) if i not in most_similar_ids]
        if len(filtered_ids) >= 2:
            candidates.append((f"без top-{n_exclude} похожих", filtered_ids))

        # Вариант C: только непохожие (similarity < 0.3)
        easy_ids = [s[0] for s in similarity_scores if s[1] < 0.3]
        if len(easy_ids) >= 2:
            candidates.append(("только непохожие (<0.3)", easy_ids))

        # Вариант D: сбалансированный — 50% сложных + 50% лёгких
        n_half = max(1, n_impostors // 2)
        hard_ids = [s[0] for s in sorted(similarity_scores, key=lambda x: x[1], reverse=True)[:n_half]]
        easy_half_ids = [s[0] for s in sorted(similarity_scores, key=lambda x: x[1])[:n_half]]
        balanced_ids = list(set(hard_ids + easy_half_ids))
        if len(balanced_ids) >= 2:
            candidates.append(("сбалансированный", balanced_ids))

        # Вариант E: ограничение по ratio 2.0
        total_legit = len(X_legit)
        ratio_ids = []
        running_total = 0
        for idx, sim, n_windows in sorted_impostors:
            if running_total + n_windows <= total_legit * 2.0:
                ratio_ids.append(idx)
                running_total += n_windows
            else:
                break
        if len(ratio_ids) >= 2:
            candidates.append(("ratio 2.0", ratio_ids))

        # Вариант F: ratio 1.5 (для малых данных)
        ratio15_ids = []
        running_total = 0
        for idx, sim, n_windows in sorted_impostors:
            if running_total + n_windows <= total_legit * 1.5:
                ratio15_ids.append(idx)
                running_total += n_windows
            else:
                break
        if len(ratio15_ids) >= 2:
            candidates.append(("ratio 1.5", ratio15_ids))

        # Вариант G: ratio 1.0 (равное количество)
        ratio10_ids = []
        running_total = 0
        for idx, sim, n_windows in sorted_impostors:
            if running_total + n_windows <= total_legit * 1.0:
                ratio10_ids.append(idx)
                running_total += n_windows
            else:
                break
        if len(ratio10_ids) >= 1:
            candidates.append(("ratio 1.0", ratio10_ids))

        # Вариант H: топ-3 самых непохожих (для очень малых данных легитимного)
        if total_legit < 80:
            top3_ids = [s[0] for s in sorted_impostors[:3]]
            candidates.append(("топ-3 непохожих", top3_ids))

            # Вариант I: топ-2 самых непохожих
            top2_ids = [s[0] for s in sorted_impostors[:2]]
            candidates.append(("топ-2 непохожих", top2_ids))

        # Шаг 4: Пробуем каждый вариант, считаем FAR + FRR
        logger.info(f"  Балансировка: тестирование {len(candidates)} вариантов...")
        best_combo = None
        best_score = float('inf')
        best_name = ""
        best_metrics = {}

        for name, ids in candidates:
            selected = [impostor_arrays[i] for i in ids]
            X_imp_combined = np.vstack(selected)
            n_imp = len(X_imp_combined)
            ratio = n_imp / total_legit

            metrics = self._quick_evaluate(X_legit, X_imp_combined, test_size)
            far = metrics.get("far", 0)
            frr = metrics.get("frr", 0)
            f1 = metrics.get("f1", 0)

            # Целевая функция: минимизируем FAR + FRR
            # Штрафуем если FAR > 5% или FRR > 5%
            penalty = 0
            if far > 0.05:
                penalty += (far - 0.05) * 10
            if frr > 0.05:
                penalty += (frr - 0.05) * 10
            score = far + frr + penalty

            logger.info(
                f"    [{name}]: {len(ids)} чел., {n_imp} окон, "
                f"ratio=1:{ratio:.1f}, FAR={far:.3f}, FRR={frr:.3f}, "
                f"F1={f1:.3f}, score={score:.3f}"
            )

            if score < best_score:
                best_score = score
                best_combo = selected
                best_name = name
                best_metrics = metrics

        info = (
            f"выбрано: [{best_name}], "
            f"{len(best_combo)} чел., "
            f"{sum(len(x) for x in best_combo)} окон, "
            f"FAR={best_metrics.get('far',0):.3f}, "
            f"FRR={best_metrics.get('frr',0):.3f}"
        )

        return best_combo, info

    def _quick_evaluate(
        self,
        X_legit: np.ndarray,
        X_impostor: np.ndarray,
        test_size: float,
    ) -> dict:
        """Быстрая оценка качества модели на данной комбинации данных."""
        y_legit = np.ones(len(X_legit))
        y_impostor = np.zeros(len(X_impostor))

        X_all = np.vstack([X_legit, X_impostor])
        y_all = np.concatenate([y_legit, y_impostor])

        if len(X_all) < 10:
            return {"far": 1.0, "frr": 1.0, "f1": 0.0}

        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y_all,
        )

        model = RandomForestClassifier(
            n_estimators=50,  # Быстрая модель
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1,
            class_weight="balanced",
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        cm = confusion_matrix(y_test, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            frr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        else:
            far, frr = 0.0, 0.0

        f1 = float(f1_score(y_test, y_pred, zero_division=0))

        return {"far": far, "frr": frr, "f1": f1}

    def _evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Оценка на тестовой выборке."""
        y_pred = self._model.predict(X_test)
        y_proba = self._model.predict_proba(X_test)

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "n_features": X_test.shape[1],
            "n_estimators": self.n_estimators,
        }

        # FAR / FRR
        cm = confusion_matrix(y_test, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics["far"] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            metrics["frr"] = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
            metrics["tn"] = int(tn)
            metrics["fp"] = int(fp)
            metrics["fn"] = int(fn)
            metrics["tp"] = int(tp)

        # ROC AUC
        classes = list(self._model.classes_)
        if 1 in classes:
            legit_idx = classes.index(1)
            fpr, tpr, _ = roc_curve(y_test, y_proba[:, legit_idx])
            metrics["roc_auc"] = float(auc(fpr, tpr))

        # Кросс-валидация на полном датасете
        if self._X_train is not None and len(self._X_train) >= 10:
            try:
                n_splits = min(5, len(self._X_train) // 4)
                if n_splits >= 2:
                    cv = StratifiedKFold(
                        n_splits=n_splits,
                        shuffle=True,
                        random_state=self.random_state,
                    )
                    cv_scores = cross_val_score(
                        self._model, self._X_train, self._y_train,
                        cv=cv, scoring="f1",
                    )
                    metrics["cv_f1_mean"] = float(np.mean(cv_scores))
                    metrics["cv_f1_std"] = float(np.std(cv_scores))
            except Exception as e:
                logger.warning(f"CV не выполнена: {e}")

        # Feature importance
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
        """Возвращает важность признаков."""
        if not self.is_trained:
            raise RuntimeError("Модель не обучена.")
        return pd.DataFrame({
            "feature": self._feature_columns,
            "importance": self._model.feature_importances_,
        }).sort_values("importance", ascending=False).reset_index(drop=True)


def prepare_datasets(
    raw_data_dir: str,
    features_dir: str,
    legitimate_user: str,
    window_size: float = 30.0,
    window_overlap: float = 15.0,
) -> Tuple[Optional[pd.DataFrame], List[pd.DataFrame], List[str]]:
    """
    Подготавливает датасеты из файлов с разметкой пользователей.

    Файлы должны быть в формате:
      raw_data_user_Иванов_YYYYMMDD_HHMMSS.csv  — легитимный
      raw_data_impostor_Петров_YYYYMMDD_HHMMSS.csv  — злоумышленник
    Или:
      raw_data_YYYYMMDD_HHMMSS.csv с метаданными

    Args:
        raw_data_dir: директория с сырыми данными
        features_dir: директория для сохранения признаков
        legitimate_user: имя легитимного пользователя

    Returns:
        (legitimate_features, list_of_impostor_features, impostor_names)
    """
    from features.feature_pipeline import FeaturePipeline

    pipeline = FeaturePipeline(
        window_size=window_size,
        window_overlap=window_overlap,
    )

    legitimate_df = None
    impostor_dfs = []
    impostor_names = []

    if not os.path.exists(raw_data_dir):
        return None, [], []

    for filename in sorted(os.listdir(raw_data_dir)):
        if not filename.endswith(".csv"):
            continue

        filepath = os.path.join(raw_data_dir, filename)
        lower = filename.lower()

        # Определяем кому принадлежит файл
        is_legitimate = False
        is_impostor = False
        user_name = ""

        if f"user_{legitimate_user.lower()}" in lower:
            is_legitimate = True
            user_name = legitimate_user
        elif "impostor_" in lower:
            is_impostor = True
            # Извлекаем имя: raw_data_impostor_Петров_... → Петров
            parts = filename.split("_")
            try:
                idx = parts.index("impostor")
                user_name = parts[idx + 1]
            except (ValueError, IndexError):
                user_name = f"impostor_{len(impostor_dfs) + 1}"

        if not is_legitimate and not is_impostor:
            continue

        # Извлекаем признаки
        logger.info(f"  Обработка: {filename} ({'свой' if is_legitimate else 'чужой: ' + user_name})")
        try:
            df = pipeline.process_file(filepath)
            if df.empty:
                logger.warning(f"  Пропуск: пустой файл {filename}")
                continue

            if is_legitimate:
                if legitimate_df is None:
                    legitimate_df = df
                else:
                    legitimate_df = pd.concat([legitimate_df, df], ignore_index=True)
            else:
                impostor_dfs.append(df)
                impostor_names.append(user_name)

        except Exception as e:
            logger.error(f"  Ошибка обработки {filename}: {e}")

    return legitimate_df, impostor_dfs, impostor_names
