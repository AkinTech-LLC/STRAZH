"""
diagnostics.py — минимальная проверка окружения CBA / STRAZH.

Проверяется только то, без чего приложение не запустится:
  1. доступны ли библиотеки, которые импортирует код;
  2. доступны ли функции, которые код импортирует лениво (pynput.Listener);
  3. импортируются ли модули проекта;
  4. можно ли включить перехват ввода на Linux (X11 RECORD).

Версии пакетов, каталоги, профили и реальный захват ввода уже проверяются
в UI (`main_window`), здесь они не дублируются.

Каждая проблема выводится коротко: что произошло → вероятная причина →
исходная ошибка (последней).

Запуск:
    python diagnostics.py
    python diagnostics.py --save report.txt
    python diagnostics.py --explain "AttributeError: record_create_context"

Из кода:
    from diagnostics import run_diagnostics, print_report

    report = run_diagnostics()
    if not report.ok:
        print_report(report)

    # В except-блоке: сообщение с причиной и исходной ошибкой.
    from diagnostics import format_error_report
    logger.error(format_error_report(exc, context="Запуск мониторинга"))
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import re
import sys
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

PROJECT_NAME = "CBA / STRAZH"
OK, FAIL, SKIP = "ok", "fail", "skip"
_MARKERS = {OK: "[ OK ]", FAIL: "[FAIL]", SKIP: "[SKIP]"}

# (модуль, обязателен, назначение)
_LIBRARIES = (
    ("pynput", True, "перехват ввода"),
    ("Xlib", True, "X11-бэкенд pynput"),
    ("numpy", True, "признаки"),
    ("pandas", True, "CSV и признаки"),
    ("sklearn", True, "модель"),
    ("joblib", True, "профили"),
    ("matplotlib", False, "графики"),
    ("evdev", False, "Wayland"),
    ("tkinter", True, "GUI"),
)

# Импортируются лениво внутри start(), поэтому импорт модулей проекта их не ловит.
_LAZY_FUNCTIONS = (("pynput.keyboard", "Listener"), ("pynput.mouse", "Listener"))

_PROJECT_MODULES = (
    "config",
    "collector.session_manager",
    "features.feature_pipeline",
    "model.profile_manager",
    "monitor.auth_monitor",
    "ui.main_window",
)

_KNOWN_ERRORS = (
    {
        "patterns": (r"record_create_context",),
        "summary": "Нет доступа к функции перехвата ввода (X11 RECORD)",
        "cause": (
            "pynput на Linux использует расширение X11 RECORD, а текущий "
            "X-сервер его не предоставляет. Обычно это Wayland/XWayland, "
            "SSH с X-forwarding, VNC или Xvfb."
        ),
    },
    {
        "patterns": (r"DisplayNameError", r"DisplayConnectionError", r"could not connect to display"),
        "summary": "Нет доступа к графическому дисплею",
        "cause": (
            "Переменная DISPLAY не задана или X-сервер недоступен: "
            "приложение запущено вне графической сессии."
        ),
    },
    {
        "patterns": (r"No module named", r"ModuleNotFoundError"),
        "summary": "Не подключена библиотека",
        "cause": (
            "Нужный пакет не установлен в текущем интерпретаторе Python "
            "или установлен в другое окружение (venv)."
        ),
    },
    {
        "patterns": (r"^ImportError", r"ImportError:"),
        "summary": "Библиотека не инициализируется",
        "cause": (
            "Пакет установлен, но при импорте возникает ошибка: "
            "несовместимая версия, повреждённая установка или "
            "отсутствующая системная зависимость."
        ),
    },
    {
        "patterns": (r"Permission denied.*\/dev\/input",),
        "summary": "Нет доступа к устройствам ввода",
        "cause": "Пользователь не имеет прав на чтение /dev/input/* (нужна группа input).",
    },
)


def _error_text(error: Any) -> str:
    """Исключение или строка → текст с трейсбеком."""
    if isinstance(error, BaseException):
        if error.__traceback__ is not None:
            return "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            ).strip()
        return f"{type(error).__name__}: {error}"
    return str(error or "").strip()


def explain_error(error: Any) -> Optional[Dict[str, str]]:
    """Возвращает {'summary', 'cause'} для известных ошибок или None."""
    text = _error_text(error)
    for entry in _KNOWN_ERRORS:
        if any(re.search(p, text, re.IGNORECASE) for p in entry["patterns"]):
            return {"summary": entry["summary"], "cause": entry["cause"]}
    return None


def format_error_report(error: Any, context: str = "") -> str:
    """Текст для лога: что произошло → вероятная причина → исходная ошибка."""
    info = explain_error(error) or {}
    summary = info.get("summary", context or "Ошибка")
    cause = info.get("cause", "Причина не распознана. Смотрите исходную ошибку ниже.")
    return "\n".join(
        [
            "=" * 60,
            f"  ОШИБКА: {context or summary}",
            "=" * 60,
            f"  Что произошло: {summary}",
            "  Вероятная причина:",
            *[f"    {line}" for line in cause.splitlines()],
            "  Исходная ошибка:",
            *[f"    {line}" for line in _error_text(error).splitlines()],
            "=" * 60,
        ]
    )


@dataclass
class Check:
    name: str
    status: str
    summary: str = ""
    cause: str = ""
    error: str = ""


@dataclass
class Report:
    checks: List[Check] = field(default_factory=list)

    @property
    def failures(self) -> List[Check]:
        return [c for c in self.checks if c.status == FAIL]

    @property
    def ok(self) -> bool:
        return not self.failures

    def format(self) -> str:
        bits = 64 if sys.maxsize > 2 ** 32 else 32
        lines = [
            "=" * 60,
            f"  {PROJECT_NAME} — проверка окружения",
            "=" * 60,
            f"  Python {sys.version.split()[0]} ({bits} бит) | "
            f"{platform.system()} {platform.release()} | сессия: {_session_type()}",
            "-" * 60,
        ]
        for check in self.checks:
            lines.append(f"{_MARKERS.get(check.status, '[????]')} {check.name}")
            if check.summary:
                lines.append(f"       Что произошло: {check.summary}")
            if check.cause:
                lines.append("       Вероятная причина:")
                lines.extend(f"         {line}" for line in check.cause.splitlines())
            if check.error:
                lines.append("       Исходная ошибка:")
                lines.extend(f"         {line}" for line in check.error.splitlines())
            lines.append("")
        lines.append("-" * 60)
        lines.append(f"ИТОГ: ошибок — {len(self.failures)}, проверок — {len(self.checks)}")
        return "\n".join(lines)


def _session_type() -> str:
    if platform.system() == "Windows":
        return "win32"
    declared = os.environ.get("XDG_SESSION_TYPE", "").lower()
    if declared in ("x11", "wayland"):
        return declared
    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland"
    return "x11" if os.environ.get("DISPLAY") else "unknown"


def _check_libraries() -> Check:
    installed, missing, optional, broken, errors = [], [], [], [], []
    cause = ""
    is_linux = platform.system() == "Linux"
    for module_name, required, purpose in _LIBRARIES:
        if module_name in ("Xlib", "evdev") and not is_linux:
            continue
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            if not required:
                optional.append(module_name)
                continue
            if isinstance(exc, ModuleNotFoundError):
                missing.append(f"{module_name} ({purpose})")
            else:
                # Модуль есть, но не инициализируется (например, нет дисплея).
                broken.append(module_name)
                if not cause:
                    cause = (explain_error(exc) or {}).get("cause", "")
            errors.append(f"{module_name}: {type(exc).__name__}: {exc}")
            continue
        version = getattr(module, "__version__", "") or (
            getattr(module, "TkVersion", "") if module_name == "tkinter" else ""
        )
        installed.append(f"{module_name} {version}".strip())

    if missing or broken:
        parts = []
        if missing:
            parts.append("не подключены: " + ", ".join(missing))
        if broken:
            parts.append("не инициализируются: " + ", ".join(broken))
        return Check(
            "Библиотеки", FAIL,
            "Проблемы с библиотеками — " + "; ".join(parts) + ".",
            cause or "Пакеты отсутствуют или установлены в другое окружение (venv).",
            "\n".join(errors),
        )
    summary = "Доступны: " + ", ".join(installed) + "."
    if optional:
        summary += " Необязательные отсутствуют: " + ", ".join(optional) + "."
    return Check("Библиотеки", OK, summary)


def _check_functions() -> Check:
    missing, skipped, errors, checked = [], [], [], 0
    for module_name, attr in _LAZY_FUNCTIONS:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            # Причина уже показана в проверке библиотек: пакета нет или он
            # не инициализируется. Здесь ошибку не дублируем.
            base = module_name.split(".")[0]
            if base not in skipped:
                skipped.append(base)
            continue
        checked += 1
        if not hasattr(module, attr):
            missing.append(f"{module_name}.{attr}")
            errors.append(f"{module_name}.{attr}: функция отсутствует")

    if missing:
        info = explain_error(errors[0]) if errors else None
        return Check(
            "Функции библиотек", FAIL,
            info["summary"] if info else "Недоступны функции: " + ", ".join(missing) + ".",
            info["cause"] if info else
            "Библиотека установлена, но нужного API в ней нет — "
            "вероятно, несовместимая версия.",
            "\n".join(errors),
        )
    summary = f"Проверено функций: {checked}."
    if skipped:
        summary += " Пропущено (библиотека недоступна): " + ", ".join(skipped) + "."
    return Check("Функции библиотек", OK if checked else SKIP, summary)


def _check_modules() -> Check:
    failed, errors = [], []
    for module_name in _PROJECT_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            failed.append(module_name)
            errors.append(f"{module_name}: {type(exc).__name__}: {exc}")
    if failed:
        return Check(
            "Модули проекта", FAIL,
            "Не импортируются модули: " + ", ".join(failed) + ".",
            "Модуль проекта не загружается из-за ошибки в коде или "
            "недоступной зависимости. Точная причина — в исходной ошибке.",
            "\n".join(errors),
        )
    return Check("Модули проекта", OK, f"Все {len(_PROJECT_MODULES)} модулей импортируются.")


_RECORD_RANGE = {
    "core_requests": (0, 0), "core_replies": (0, 0),
    "ext_requests": (0, 0, 0, 0), "ext_replies": (0, 0, 0, 0),
    "delivered_events": (0, 0), "device_events": (0, 0xFF),
    "errors": (0, 0), "client_started": False, "client_died": False,
}


def _check_input_access() -> Check:
    name = "Перехват ввода (X11 RECORD)"
    if platform.system() != "Linux":
        return Check(name, SKIP, "Проверка нужна только на Linux.")

    display_name = os.environ.get("DISPLAY", "")
    if not display_name:
        cause = "Переменная DISPLAY не задана — графическая сессия недоступна."
        if _session_type() == "wayland":
            cause = ("Активна Wayland-сессия без XWayland: pynput не может "
                     "перехватывать глобальный ввод.")
        return Check(name, FAIL, "Нет доступа к X-серверу.", cause, "DISPLAY не задан")

    display = None
    try:
        from Xlib import display as xdisplay
        from Xlib.ext import record

        display = xdisplay.Display(display_name)
        context = display.record_create_context(0, [record.AllClients], [_RECORD_RANGE])
        try:
            display.record_disable_context(context)
            display.flush()
        except Exception:
            pass
        return Check(name, OK, f"RECORD доступен (DISPLAY={display_name}), "
                               "перехват можно включить.")
    except Exception as exc:
        info = explain_error(exc) or {
            "summary": "Не удалось включить перехват ввода.",
            "cause": "X-сервер отклонил запрос RECORD. Точная причина — "
                     "в исходной ошибке.",
        }
        # В отчёте — одна строка; полный трейсбек доступен в format_error_report.
        return Check(name, FAIL, info["summary"], info["cause"],
                     f"{type(exc).__name__}: {exc}")
    finally:
        if display is not None:
            try:
                display.close()
            except Exception:
                pass


def run_diagnostics() -> Report:
    """Выполняет проверки. Исключений не выбрасывает."""
    report = Report()
    for check_func in (_check_libraries, _check_functions, _check_modules,
                       _check_input_access):
        try:
            report.checks.append(check_func())
        except Exception as exc:  # диагностика не должна падать сама
            report.checks.append(
                Check(
                    getattr(check_func, "__name__", "проверка"), FAIL,
                    "Ошибка в самой диагностике.",
                    type(exc).__name__,
                    _error_text(exc),
                )
            )
    return report


def print_report(report: Report, stream=None) -> bool:
    """Печатает отчёт и возвращает report.ok."""
    stream = stream or sys.stdout
    text = report.format() + "\n"
    try:
        stream.write(text)
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "ascii"
        stream.write(text.encode(encoding, "replace").decode(encoding, "replace"))
    try:
        stream.flush()
    except Exception:
        pass
    return report.ok


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"{PROJECT_NAME} — минимальная проверка окружения"
    )
    parser.add_argument("--save", metavar="PATH", help="сохранить отчёт в файл")
    parser.add_argument("--explain", metavar="ERROR_TEXT",
                        help="разобрать текст ошибки и выйти")
    args = parser.parse_args(argv)

    if args.explain:
        print(format_error_report(args.explain, context="Разбор ошибки"))
        return 0

    report = run_diagnostics()
    print_report(report)

    if args.save:
        try:
            with open(args.save, "w", encoding="utf-8") as f:
                f.write(report.format() + "\n")
            print(f"Отчёт сохранён: {args.save}")
        except Exception as exc:
            print(f"Не удалось сохранить отчёт: {exc}", file=sys.stderr)

    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
