@echo off
setlocal
cd /d "%~dp0"
set "BUILD_PYTHON=D:\Github\RT-DETR\.venv\Scripts\python.exe"

if not exist "%BUILD_PYTHON%" (
    echo [ERROR] CUDA Python not found: %BUILD_PYTHON%
    goto :failed
)
if not exist "%~dp0image_processing_review_ui.spec" (
    echo [ERROR] Missing image_processing_review_ui.spec
    goto :failed
)

echo [1/4] Checking CUDA environment...
"%BUILD_PYTHON%" -c "import sys,torch,numpy; print(sys.executable); print('Torch:',torch.__version__,'NumPy:',numpy.__version__); assert torch.cuda.is_available(), 'CUDA is unavailable'; assert numpy.__version__ == '2.2.6', 'NumPy version changed: review build pins before updating'; print('GPU:',torch.cuda.get_device_name(0))"
if errorlevel 1 goto :failed

echo [2/4] Updating packaging tools and Matplotlib...
"%BUILD_PYTHON%" -m pip --version >nul 2>&1
if errorlevel 1 (
    echo pip is missing. Installing bundled pip into the CUDA environment...
    "%BUILD_PYTHON%" -m ensurepip --upgrade
    if errorlevel 1 goto :failed
)
"%BUILD_PYTHON%" -m pip --version
if errorlevel 1 goto :failed
echo Internet access is required. NumPy stays at 2.2.6; Torch is not upgraded.
"%BUILD_PYTHON%" -m pip install --upgrade --upgrade-strategy only-if-needed PyInstaller pyinstaller-hooks-contrib matplotlib "numpy==2.2.6"
if errorlevel 1 goto :failed

echo [3/4] Verifying imports and GPU preprocessing...
"%BUILD_PYTHON%" -c "import PyInstaller,matplotlib,numpy,torch,cv2,tkinter; import advanced_processing as ap; from image_processing_review_ui import ProcessingParams; assert torch.cuda.is_available(); ap.advanced_processing(numpy.zeros((64,64),numpy.uint8),ProcessingParams(mode='Feature Stack')); assert ap.backend_status() == 'GPU CUDA', ap.backend_status(); print('Preflight OK: GPU CUDA; Matplotlib',matplotlib.__version__)"
if errorlevel 1 goto :failed

echo [4/4] Building EXE with CUDA dependencies. This may take several minutes...
"%BUILD_PYTHON%" -m PyInstaller --clean --noconfirm --distpath "%~dp0dist\annotation_release" --workpath "%~dp0build\annotation_release" "%~dp0image_processing_review_ui.spec"
if errorlevel 1 goto :failed
echo [OK] Build completed: %~dp0dist\annotation_release
echo Test the EXE's Feature Stack mode and confirm GPU CUDA before distributing.
pause
exit /b 0

:failed
echo [ERROR] Update, verification or build failed. See the error above.
echo Any older EXE in the output directory is NOT a successful new build.
pause
exit /b 1
