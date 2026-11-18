@echo off
cd /d "%~dp0"
if exist "D:\Github\RT-DETR\.venv\Scripts\python.exe" (
    "D:\Github\RT-DETR\.venv\Scripts\python.exe" "%~dp0image_processing_review_ui.py" %*
) else (
    echo CUDA Python not found. Starting with default Python / CPU fallback.
    python "%~dp0image_processing_review_ui.py" %*
)
if errorlevel 1 pause
