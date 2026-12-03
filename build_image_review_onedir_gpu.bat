@echo off
setlocal
cd /d "%~dp0"
if not defined REVIEW_BUILD_PYTHON set "REVIEW_BUILD_PYTHON=D:\Github\RT-DETR\.venv\Scripts\python.exe"
if exist "dist\annotation_onedir_gpu\ImageReviewGPU" (
    echo Rename the existing GPU output folder before rebuilding.
    exit /b 1
)
"%REVIEW_BUILD_PYTHON%" -m PyInstaller --onedir --windowed --noupx --name ImageReviewGPU --distpath "dist\annotation_onedir_gpu" --workpath "build\annotation_onedir_gpu" --hidden-import advanced_processing_gpu --exclude-module torchvision --exclude-module torchaudio --exclude-module matplotlib --exclude-module pandas --exclude-module scipy --exclude-module IPython --exclude-module PyQt5 --exclude-module PyQt6 --exclude-module PySide6 image_review_gpu_entry.py
if errorlevel 1 exit /b 1
set "EXE=dist\annotation_onedir_gpu\ImageReviewGPU\ImageReviewGPU.exe"
set "REPORT=%TEMP%\image-review-gpu-%RANDOM%-%RANDOM%.json"
start "" /wait "%EXE%" --verify-gpu "%REPORT%"
if errorlevel 1 goto :failed
type "%REPORT%"
start "" /wait "%EXE%" --verify-package "%REPORT%.ui.json"
if errorlevel 1 goto :failed
type "%REPORT%.ui.json"
exit /b 0
:failed
echo Verification failed. Reports: "%REPORT%" and "%REPORT%.ui.json"
exit /b 1
