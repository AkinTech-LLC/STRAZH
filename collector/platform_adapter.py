"""
Адаптер платформы — абстрагирует перехват ввода для Windows и Linux.

На Windows и Linux (X11) используется pynput.
На Linux (Wayland / Astra Linux) может потребоваться evdev — 
в этом случае переключение происходит автоматически.
"""

import logging
import platform

logger = logging.getLogger(__name__)


def get_platform_info() -> dict:
    """Возвращает информацию о текущей платформе."""
    info = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "display_server": "unknown",
        "input_backend": "unknown",
    }

    if info["system"] == "Windows":
        info["display_server"] = "win32"
        info["input_backend"] = "pynput"
    elif info["system"] == "Linux":
        info["display_server"] = _detect_display_server()
        info["input_backend"] = _select_input_backend(info["display_server"])

    return info


def _detect_display_server() -> str:
    """Определяет тип дисплейного сервера на Linux."""
    import os

    # Проверяем переменные окружения
    xdg_session = os.environ.get("XDG_SESSION_TYPE", "").lower()
    if xdg_session == "wayland":
        return "wayland"
    if xdg_session == "x11":
        return "x11"

    # Проверяем наличие DISPLAY (X11)
    if os.environ.get("DISPLAY"):
        return "x11"

    # Проверяем WAYLAND_DISPLAY
    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland"

    return "unknown"


def _select_input_backend(display_server: str) -> str:
    """Выбирает бэкенд перехвата ввода в зависимости от дисплейного сервера."""
    if display_server == "x11":
        return "pynput"
    elif display_server == "wayland":
        # На Wayland pynput не работает, нужен evdev
        try:
            import evdev  # noqa: F401
            return "evdev"
        except ImportError:
            logger.warning(
                "Wayland обнаружен, но evdev не установлен. "
                "Установите: pip install evdev. "
                "Попробуем использовать pynput (может не работать)."
            )
            return "pynput"
    else:
        return "pynput"


def check_permissions() -> dict:
    """Проверяет наличие необходимых разрешений для перехвата ввода."""
    result = {
        "keyboard": False,
        "mouse": False,
        "message": "",
    }

    info = get_platform_info()

    if info["system"] == "Windows":
        # На Windows обычно разрешения не нужны
        result["keyboard"] = True
        result["mouse"] = True
        result["message"] = "Windows: разрешения не требуются."

    elif info["system"] == "Linux":
        import os

        if info["input_backend"] == "evdev":
            # evdev требует доступ к /dev/input/*
            input_devices = [
                f for f in os.listdir("/dev/input/")
                if f.startswith("event")
            ] if os.path.exists("/dev/input/") else []

            if not input_devices:
                result["message"] = "Не найдены устройства ввода в /dev/input/"
            else:
                # Проверяем доступ к первому устройству
                test_device = f"/dev/input/{input_devices[0]}"
                if os.access(test_device, os.R_OK):
                    result["keyboard"] = True
                    result["mouse"] = True
                    result["message"] = "evdev: доступ к устройствам ввода есть."
                else:
                    result["message"] = (
                        f"Нет доступа к {test_device}. "
                        "Добавьте пользователя в группу input: "
                        "sudo usermod -aG input $USER"
                    )
        else:
            # pynput на X11 — обычно работает без дополнительных разрешений
            try:
                from pynput import keyboard as kb  # noqa: F401
                result["keyboard"] = True
                result["mouse"] = True
                result["message"] = "pynput: библиотека доступна."
            except ImportError:
                result["message"] = (
                    "pynput не установлен. "
                    "Установите: pip install pynput"
                )
            except Exception as e:
                result["message"] = f"Ошибка инициализации pynput: {e}"

    return result


def print_platform_report():
    """Выводит отчёт о платформе и готовности к работе."""
    info = get_platform_info()
    perms = check_permissions()

    print("=" * 50)
    print("  CBA — Диагностика платформы")
    print("=" * 50)
    print(f"  ОС:              {info['system']} {info['release']}")
    print(f"  Версия:          {info['version']}")
    print(f"  Архитектура:     {info['machine']}")
    print(f"  Дисплей:         {info['display_server']}")
    print(f"  Бэкенд ввода:   {info['input_backend']}")
    print(f"  Клавиатура:      {'OK' if perms['keyboard'] else 'НЕТ ДОСТУПА'}")
    print(f"  Мышь:            {'OK' if perms['mouse'] else 'НЕТ ДОСТУПА'}")
    print(f"  Сообщение:       {perms['message']}")
    print("=" * 50)

    return perms["keyboard"] and perms["mouse"]


if __name__ == "__main__":
    ok = print_platform_report()
    if not ok:
        print("\n⚠ Система не готова к перехвату ввода. См. сообщение выше.")
    else:
        print("\n✓ Система готова к работе.")
