@echo off
setlocal
cd /d "%~dp0"
if not defined REVIEW_BUILD_PYTHON set "REVIEW_BUILD_PYTHON=python"
if exist "dist\annotation_onedir_cpu\ImageReview" (
    echo Output folder already exists. Rename it before rebuilding.
    exit /b 1
)
"%REVIEW_BUILD_PYTHON%" -m PyInstaller --onedir --windowed --noupx --name ImageReview --distpath "dist\annotation_onedir_cpu" --workpath "build\annotation_onedir_cpu" --specpath "." --exclude-module advanced_processing_gpu --exclude-module torch --exclude-module torchvision --exclude-module scipy --exclude-module matplotlib --exclude-module pandas --exclude-module IPython --exclude-module PyQt5 --exclude-module PyQt6 --exclude-module PySide6 image_processing_review_ui.py
if errorlevel 1 exit /b 1
set "REPORT=%TEMP%\image-review-verify-%RANDOM%-%RANDOM%.json"
start "" /wait "dist\annotation_onedir_cpu\ImageReview\ImageReview.exe" --verify-package "%REPORT%"
if errorlevel 1 exit /b 1
"%REVIEW_BUILD_PYTHON%" -c "import json,sys; assert json.load(open(sys.argv[1],encoding='utf-8'))['ok']" "%REPORT%"
if errorlevel 1 exit /b 1
echo Verified: copy the entire dist\annotation_onedir_cpu\ImageReview folder.
