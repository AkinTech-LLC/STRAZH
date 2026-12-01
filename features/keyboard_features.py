"""
Извлечение признаков клавиатурного ввода.

Из сырых событий (key_down / key_up) вычисляются:
- Dwell time: время удержания клавиши (от нажатия до отпускания)
- Flight time: время между отпусканием одной клавиши и нажатием следующей
- Digraph latency: время между нажатиями двух последовательных клавиш
- Скорость набора (символов/мин)
- Статистика по всем метрикам: среднее, медиана, std, квантили
"""

import numpy as np
from typing import List, Dict, Optional


def extract_keyboard_features(events: List[Dict]) -> Dict[str, float]:
    """
    Извлекает поведенческие признаки из событий клавиатуры.

    Args:
        events: список событий клавиатуры из CSV
                (каждое событие — dict с полями timestamp, event_type, key_id, duration)

    Returns:
        Словарь признаков {имя_признака: значение}
    """
    # Разделяем на нажатия и отпускания
    key_downs = [e for e in events if e["event_type"] == "key_down"]
    key_ups = [e for e in events if e["event_type"] == "key_up"]

    features = {}

    # ── Количественные признаки ──
    features["kb_total_keystrokes"] = len(key_downs)
    features["kb_total_releases"] = len(key_ups)

    if len(key_downs) < 3:
        # Слишком мало данных — возвращаем нули
        return _empty_keyboard_features()

    # ── Dwell Time (время удержания клавиши) ──
    dwell_times = [e["duration"] for e in key_ups if e["duration"] > 0]
    if dwell_times:
        features.update(_compute_stats(dwell_times, "kb_dwell"))
    else:
        features.update(_compute_stats([0.0], "kb_dwell"))

    # ── Flight Time (время между отпусканием и следующим нажатием) ──
    flight_times = _compute_flight_times(key_ups, key_downs)
    if flight_times:
        features.update(_compute_stats(flight_times, "kb_flight"))
    else:
        features.update(_compute_stats([0.0], "kb_flight"))

    # ── Digraph Latency (время между двумя последовательными нажатиями) ──
    digraph_latencies = []
    sorted_downs = sorted(key_downs, key=lambda e: e["timestamp"])
    for i in range(1, len(sorted_downs)):
        latency = sorted_downs[i]["timestamp"] - sorted_downs[i - 1]["timestamp"]
        if 0 < latency < 5.0:  # Отсекаем паузы больше 5 секунд
            digraph_latencies.append(latency)

    if digraph_latencies:
        features.update(_compute_stats(digraph_latencies, "kb_digraph"))
    else:
        features.update(_compute_stats([0.0], "kb_digraph"))

    # ── Скорость набора ──
    if len(sorted_downs) >= 2:
        total_time = sorted_downs[-1]["timestamp"] - sorted_downs[0]["timestamp"]
        if total_time > 0:
            # Символов в минуту
            features["kb_typing_speed_cpm"] = (len(sorted_downs) / total_time) * 60
        else:
            features["kb_typing_speed_cpm"] = 0.0
    else:
        features["kb_typing_speed_cpm"] = 0.0

    # ── Паузы (интервалы > 2 секунд) ──
    pauses = [d for d in digraph_latencies if d > 2.0]
    features["kb_pause_count"] = len(pauses)
    features["kb_pause_ratio"] = (
        len(pauses) / len(digraph_latencies) if digraph_latencies else 0.0
    )

    # ── Распределение по типам клавиш ──
    key_types = _classify_keys(key_downs)
    total_keys = max(len(key_downs), 1)
    features["kb_ratio_alpha"] = key_types.get("alpha", 0) / total_keys
    features["kb_ratio_digit"] = key_types.get("digit", 0) / total_keys
    features["kb_ratio_special"] = key_types.get("special", 0) / total_keys
    features["kb_ratio_punct"] = key_types.get("punct", 0) / total_keys

    return features


def _compute_flight_times(
    key_ups: List[Dict], key_downs: List[Dict]
) -> List[float]:
    """
    Вычисляет flight times — интервалы между отпусканием одной клавиши
    и нажатием следующей.
    """
    sorted_ups = sorted(key_ups, key=lambda e: e["timestamp"])
    sorted_downs = sorted(key_downs, key=lambda e: e["timestamp"])

    flight_times = []
    down_idx = 0

    for up_event in sorted_ups:
        up_time = up_event["timestamp"]
        # Ищем ближайшее нажатие ПОСЛЕ данного отпускания
        while down_idx < len(sorted_downs) and sorted_downs[down_idx]["timestamp"] <= up_time:
            down_idx += 1
        if down_idx < len(sorted_downs):
            flight = sorted_downs[down_idx]["timestamp"] - up_time
            if 0 < flight < 5.0:  # Отсекаем большие паузы
                flight_times.append(flight)

    return flight_times


def _classify_keys(key_downs: List[Dict]) -> Dict[str, int]:
    """Классифицирует нажатия по типу клавиши."""
    counts = {"alpha": 0, "digit": 0, "special": 0, "punct": 0, "other": 0}

    for event in key_downs:
        key_id = event.get("key_id", "")
        if key_id.startswith("special_"):
            counts["special"] += 1
        elif key_id == "alpha" or (key_id.startswith("vk_") and _is_alpha_vk(key_id)):
            counts["alpha"] += 1
        elif key_id == "digit" or (key_id.startswith("vk_") and _is_digit_vk(key_id)):
            counts["digit"] += 1
        elif key_id == "punct":
            counts["punct"] += 1
        else:
            counts["other"] += 1

    return counts


def _is_alpha_vk(key_id: str) -> bool:
    """Проверяет, является ли vk-код буквенной клавишей."""
    try:
        vk = int(key_id.split("_")[1])
        return 65 <= vk <= 90  # A-Z
    except (IndexError, ValueError):
        return False


def _is_digit_vk(key_id: str) -> bool:
    """Проверяет, является ли vk-код цифровой клавишей."""
    try:
        vk = int(key_id.split("_")[1])
        return 48 <= vk <= 57 or 96 <= vk <= 105  # 0-9 и NumPad 0-9
    except (IndexError, ValueError):
        return False


def _compute_stats(values: List[float], prefix: str) -> Dict[str, float]:
    """
    Вычисляет набор статистик для списка значений.

    Возвращает: mean, median, std, min, max, q25, q75
    """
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


def _empty_keyboard_features() -> Dict[str, float]:
    """Возвращает нулевые признаки при недостатке данных."""
    features = {
        "kb_total_keystrokes": 0,
        "kb_total_releases": 0,
        "kb_typing_speed_cpm": 0.0,
        "kb_pause_count": 0,
        "kb_pause_ratio": 0.0,
        "kb_ratio_alpha": 0.0,
        "kb_ratio_digit": 0.0,
        "kb_ratio_special": 0.0,
        "kb_ratio_punct": 0.0,
    }
    for prefix in ["kb_dwell", "kb_flight", "kb_digraph"]:
        for suffix in ["mean", "median", "std", "min", "max", "q25", "q75"]:
            features[f"{prefix}_{suffix}"] = 0.0
    return features


def get_feature_names() -> List[str]:
    """Возвращает список всех имён признаков клавиатуры (в фиксированном порядке)."""
    return sorted(_empty_keyboard_features().keys())
