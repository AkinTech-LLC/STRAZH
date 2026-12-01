@echo off
chcp 65001 >nul 2>nul
echo ==========================================
echo   Установка зависимостей
echo ==========================================
echo.

python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ОШИБКА] Python не найден!
    echo Установите Python 3.9+ по ссылке https://www.python.org/downloads/
    echo Установите флажок "Add Python to PATH" во время установки
    pause
    exit /b 1
)

echo [OK] Python найден:
python --version
echo.

pip --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ОШИБКА] pip не найден!
    pause
    exit /b 1
)

echo [OK] pip найден
echo.
echo Установка библиотек...
echo.
pip install pynput scikit-learn numpy pandas matplotlib joblib scipy

if %errorlevel% neq 0 (
    echo [ОШИБКА] Установка не удалась. Попробуйте запустить как администратор.
    pause
    exit /b 1
)

echo.
echo ==========================================
echo   Установка завершена!
echo ==========================================
echo.
echo Для запуска:
echo   python main.py           - графический интерфейс
echo   python main.py --help    - все команды
echo.
pause
