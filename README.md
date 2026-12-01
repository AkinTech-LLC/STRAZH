# CBA — Continuous Behavioral Authentication

Система непрерывной поведенческой аутентификации на рабочих местах КИИ.

## Быстрый старт

### 1. Установка зависимостей

```bash
# Windows (cmd или PowerShell)
pip install -r requirements.txt

# Linux (Astra Linux Смоленск)
pip3 install -r requirements.txt
```

### 2. Диагностика платформы

Проверяет, что система готова к перехвату ввода:

```bash
python main.py --diagnose
```

### 3. Сбор данных

Запись поведенческих данных (по умолчанию 5 минут):

```bash
# Сбор 5 минут
python main.py --collect

# Сбор 15 минут
python main.py --collect 15
```

Работайте за компьютером как обычно. Нажмите Ctrl+C для досрочной остановки.
Данные сохраняются в `data/raw/`.

### 4. Запуск GUI (в разработке)

```bash
python main.py
```

## Структура проекта

```
cba/
├── main.py              # Точка входа
├── config.py            # Конфигурация
├── requirements.txt     # Зависимости
├── collector/           # Модуль сбора данных
│   ├── keyboard_collector.py
│   ├── mouse_collector.py
│   ├── platform_adapter.py
│   └── session_manager.py
├── features/            # Извлечение признаков (TODO)
├── model/               # ML модель (TODO)
├── storage/             # Хранение данных (TODO)
├── monitor/             # Мониторинг (TODO)
├── ui/                  # GUI интерфейс (TODO)
├── data/                # Данные (не в git)
│   ├── raw/             # Сырые данные сессий
│   ├── features/        # Извлечённые признаки
│   └── models/          # Обученные модели
└── tests/               # Тесты
```

## Что записывается

Система фиксирует **только физические параметры** взаимодействия:

- **Клавиатура**: время нажатия/отпускания, длительность удержания, коды клавиш
  (НЕ символы — содержание текста не записывается)
- **Мышь**: координаты, скорость, ускорение, клики, прокрутка

## Совместимость

- Windows 10/11
- Astra Linux SE «Смоленск» (X11 / Wayland через evdev)
