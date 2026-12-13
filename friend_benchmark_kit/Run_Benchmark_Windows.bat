@echo off
setlocal
title TritonCryoEM v0.2.1 - Friend 1-Click GPU Benchmark
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap_windows.ps1" %*
set EXIT_CODE=%ERRORLEVEL%
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Benchmark exited with code %EXIT_CODE%. Please send a screenshot to your friend.
    if "%TRITON_BENCH_NOPAUSE%"=="" pause
    exit /b %EXIT_CODE%
)
echo.
echo [DONE] Benchmark finished! Check the opened results_out folder for the .zip bundle.
if "%TRITON_BENCH_NOPAUSE%"=="" pause
