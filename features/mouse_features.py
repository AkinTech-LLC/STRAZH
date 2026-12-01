"""
Извлечение признаков мыши.

Из сырых событий (move / click / scroll) вычисляются:
- Скорость движения: среднее, пиковое, вариативность
- Кривизна траектории: отношение пройденного пути к прямой линии
- Паттерны кликов: частота, интервалы между кликами
- Прокрутка: частота, направление
- Общая активность: соотношение движений / кликов / прокруток
"""

import math
import numpy as np
from typing import List, Dict


def extract_mouse_features(events: List[Dict]) -> Dict[str, float]:
    """
    Извлекает поведенческие признаки из событий мыши.

    Args:
        events: список событий мыши из CSV

    Returns:
        Словарь признаков {имя_признака: значение}
    """
    moves = [e for e in events if e["event_type"] == "move"]
    clicks = [e for e in events if e["event_type"] == "click"]
    scrolls = [e for e in events if e["event_type"] == "scroll"]

    features = {}

    # ── Количественные ──
    features["ms_total_moves"] = len(moves)
    features["ms_total_clicks"] = len(clicks)
    features["ms_total_scrolls"] = len(scrolls)

    total_events = max(len(moves) + len(clicks) + len(scrolls), 1)
    features["ms_ratio_moves"] = len(moves) / total_events
    features["ms_ratio_clicks"] = len(clicks) / total_events
    features["ms_ratio_scrolls"] = len(scrolls) / total_events

    if len(moves) < 5:
        return _empty_mouse_features()

    # ── Скорость движения ──
    speeds = [e["speed"] for e in moves if e["speed"] > 0]
    if speeds:
        features.update(_compute_stats(speeds, "ms_speed"))
    else:
        features.update(_compute_stats([0.0], "ms_speed"))

    # ── Ускорение (изменение скорости между соседними точками) ──
    accelerations = _compute_accelerations(moves)
    if accelerations:
        features.update(_compute_stats(accelerations, "ms_accel"))
    else:
        features.update(_compute_stats([0.0], "ms_accel"))

    # ── Кривизна траектории ──
    curvatures = _compute_trajectory_curvatures(moves)
    if curvatures:
        features.update(_compute_stats(curvatures, "ms_curvature"))
    else:
        features.update(_compute_stats([0.0], "ms_curvature"))

    # ── Углы поворота ──
    angles = _compute_direction_changes(moves)
    if angles:
        features.update(_compute_stats(angles, "ms_angle"))
    else:
        features.update(_compute_stats([0.0], "ms_angle"))

    # ── Паузы в движении (интервалы > 1 секунды без движения) ──
    move_pauses = _compute_movement_pauses(moves)
    features["ms_pause_count"] = len(move_pauses)
    if move_pauses:
        features["ms_pause_mean"] = float(np.mean(move_pauses))
        features["ms_pause_total"] = float(np.sum(move_pauses))
    else:
        features["ms_pause_mean"] = 0.0
        features["ms_pause_total"] = 0.0

    # ── Клики ──
    if len(clicks) >= 2:
        click_intervals = _compute_click_intervals(clicks)
        if click_intervals:
            features.update(_compute_stats(click_intervals, "ms_click_interval"))
        else:
            features.update(_compute_stats([0.0], "ms_click_interval"))

        # Распределение кнопок
        left_clicks = sum(
            1 for c in clicks if c.get("button", "") == "left"
        )
        right_clicks = sum(
            1 for c in clicks if c.get("button", "") == "right"
        )
        total_clicks = max(len(clicks), 1)
        features["ms_left_click_ratio"] = left_clicks / total_clicks
        features["ms_right_click_ratio"] = right_clicks / total_clicks

        # Частота кликов (кликов/мин)
        click_time_span = clicks[-1]["timestamp"] - clicks[0]["timestamp"]
        if click_time_span > 0:
            features["ms_click_rate"] = (len(clicks) / click_time_span) * 60
        else:
            features["ms_click_rate"] = 0.0
    else:
        features.update(_compute_stats([0.0], "ms_click_interval"))
        features["ms_left_click_ratio"] = 0.0
        features["ms_right_click_ratio"] = 0.0
        features["ms_click_rate"] = 0.0

    # ── Прокрутка ──
    if scrolls:
        scroll_dy = [abs(e.get("dy", 0)) for e in scrolls if e.get("dy", 0) != 0]
        if scroll_dy:
            features["ms_scroll_intensity_mean"] = float(np.mean(scroll_dy))
        else:
            features["ms_scroll_intensity_mean"] = 0.0

        if len(scrolls) >= 2:
            scroll_time_span = scrolls[-1]["timestamp"] - scrolls[0]["timestamp"]
            if scroll_time_span > 0:
                features["ms_scroll_rate"] = (len(scrolls) / scroll_time_span) * 60
            else:
                features["ms_scroll_rate"] = 0.0
        else:
            features["ms_scroll_rate"] = 0.0
    else:
        features["ms_scroll_intensity_mean"] = 0.0
        features["ms_scroll_rate"] = 0.0

    return features


def _compute_accelerations(moves: List[Dict]) -> List[float]:
    """Вычисляет ускорение (изменение скорости между точками)."""
    accelerations = []
    for i in range(1, len(moves)):
        dt = moves[i]["timestamp"] - moves[i - 1]["timestamp"]
        if dt > 0:
            dv = moves[i]["speed"] - moves[i - 1]["speed"]
            accel = abs(dv / dt)
            if accel < 100000:  # Фильтр выбросов
                accelerations.append(accel)
    return accelerations


def _compute_trajectory_curvatures(
    moves: List[Dict], segment_size: int = 10
) -> List[float]:
    """
    Вычисляет кривизну траектории на сегментах.

    Кривизна = пройденный путь / прямое расстояние между началом и концом.
    Значение 1.0 = идеально прямая линия, >1.0 = кривая.
    """
    curvatures = []

    for i in range(0, len(moves) - segment_size, segment_size // 2):
        segment = moves[i : i + segment_size]

        # Пройденный путь (сумма расстояний между точками)
        path_length = 0.0
        for j in range(1, len(segment)):
            dx = segment[j]["x"] - segment[j - 1]["x"]
            dy = segment[j]["y"] - segment[j - 1]["y"]
            path_length += math.sqrt(dx * dx + dy * dy)

        # Прямое расстояние от начала до конца
        direct_dx = segment[-1]["x"] - segment[0]["x"]
        direct_dy = segment[-1]["y"] - segment[0]["y"]
        direct_distance = math.sqrt(direct_dx * direct_dx + direct_dy * direct_dy)

        if direct_distance > 5:  # Минимальное расстояние чтобы избежать шума
            curvature = path_length / direct_distance
            if curvature < 50:  # Фильтр выбросов
                curvatures.append(curvature)

    return curvatures


def _compute_direction_changes(moves: List[Dict]) -> List[float]:
    """Вычисляет углы поворота между последовательными сегментами движения."""
    angles = []

    for i in range(2, len(moves)):
        dx1 = moves[i - 1]["x"] - moves[i - 2]["x"]
        dy1 = moves[i - 1]["y"] - moves[i - 2]["y"]
        dx2 = moves[i]["x"] - moves[i - 1]["x"]
        dy2 = moves[i]["y"] - moves[i - 1]["y"]

        len1 = math.sqrt(dx1 * dx1 + dy1 * dy1)
        len2 = math.sqrt(dx2 * dx2 + dy2 * dy2)

        if len1 > 2 and len2 > 2:  # Минимальное перемещение
            # Косинус угла между векторами
            cos_angle = (dx1 * dx2 + dy1 * dy2) / (len1 * len2)
            cos_angle = max(-1.0, min(1.0, cos_angle))  # Клиппинг для acos
            angle = math.degrees(math.acos(cos_angle))
            angles.append(angle)

    return angles


def _compute_movement_pauses(moves: List[Dict], threshold: float = 1.0) -> List[float]:
    """Находит паузы в движении мыши (интервалы > threshold секунд)."""
    pauses = []
    for i in range(1, len(moves)):
        dt = moves[i]["timestamp"] - moves[i - 1]["timestamp"]
        if dt > threshold:
            pauses.append(dt)
    return pauses


def _compute_click_intervals(clicks: List[Dict]) -> List[float]:
    """Вычисляет интервалы между кликами."""
    # Берём только нажатия (pressed=True), не отпускания
    presses = sorted(
        [c for c in clicks if c.get("pressed", True)],
        key=lambda c: c["timestamp"],
    )
    intervals = []
    for i in range(1, len(presses)):
        dt = presses[i]["timestamp"] - presses[i - 1]["timestamp"]
        if 0 < dt < 30:  # Отсекаем слишком большие интервалы
            intervals.append(dt)
    return intervals


def _compute_stats(values: List[float], prefix: str) -> Dict[str, float]:
    """Вычисляет набор статистик."""
    arr = np.array(values)
    return {
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_median": float(np.median(arr)),
        f"{prefix}_std": float(np.std(arr)),
        f"{prefix}_min": float(np.min(arr)),
        f"{prefix}_max": float(np.max(arr)),
        f"{prefix}_q25": float(np.percentile(arr, 25)),
        f"{prefix}_q75": float(np.percentile(arr, 75)),
    }


def _empty_mouse_features() -> Dict[str, float]:
    """Возвращает нулевые признаки при недостатке данных."""
    features = {
        "ms_total_moves": 0,
        "ms_total_clicks": 0,
        "ms_total_scrolls": 0,
        "ms_ratio_moves": 0.0,
        "ms_ratio_clicks": 0.0,
        "ms_ratio_scrolls": 0.0,
        "ms_pause_count": 0,
        "ms_pause_mean": 0.0,
        "ms_pause_total": 0.0,
        "ms_left_click_ratio": 0.0,
        "ms_right_click_ratio": 0.0,
        "ms_click_rate": 0.0,
        "ms_scroll_intensity_mean": 0.0,
        "ms_scroll_rate": 0.0,
    }
    for prefix in ["ms_speed", "ms_accel", "ms_curvature", "ms_angle", "ms_click_interval"]:
        for suffix in ["mean", "median", "std", "min", "max", "q25", "q75"]:
            features[f"{prefix}_{suffix}"] = 0.0
    return features


def get_feature_names() -> List[str]:
    """Возвращает список всех имён признаков мыши (в фиксированном порядке)."""
    return sorted(_empty_mouse_features().keys())
