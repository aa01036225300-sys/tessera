@echo off
chcp 65001 >nul
title TESSERA — Build ^& Launch
cd /d "%~dp0"

where cargo >nul 2>nul
if %errorlevel% neq 0 (
    echo [ОШИБКА] Rust не найден. Скачайте и установите rustup: https://rustup.rs
    pause
    exit /b 1
)

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ОШИБКА] Python не найден. Скачайте Python 3.10+ с https://python.org ^(с галочкой Add Python to PATH^)
    pause
    exit /b 1
)

if not exist "resource_packs" mkdir resource_packs

if not exist "target\release\tessera-launcher.exe" (
    echo [TESSERA] Первая сборка движка и лаунчера в режиме Release...
    cargo build --release
    if errorlevel 1 (
        echo.
        echo [ОШИБКА] Сборка завершилась с ошибкой. Смотрите текст выше.
        pause
        exit /b 1
    )
)

if not exist "target\release\tessera-launcher.exe" (
    echo [ОШИБКА] Файл target\release\tessera-launcher.exe не найден после сборки.
    pause
    exit /b 1
)

echo [TESSERA] Запуск нативного лаунчера...
start "" "target\release\tessera-launcher.exe"
