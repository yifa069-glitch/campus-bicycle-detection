@echo off
setlocal
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"
set "YOLO_CONFIG_DIR=%CD%\.settings"
set "ENV=.venv"
if exist "%ENV%\Scripts\python.exe" goto deps
py -3.14 -c "import sys,tkinter; assert sys.maxsize>2**32" >nul 2>&1
if not errorlevel 1 (
    py -3.14 -m venv "%ENV%"
    goto created
)
python -c "import sys,tkinter; assert sys.version_info[:2]==(3,14) and sys.maxsize>2**32" >nul 2>&1
if not errorlevel 1 (
    python -m venv "%ENV%"
    goto created
)
py -3.11 -c "import sys,tkinter; assert sys.maxsize>2**32" >nul 2>&1
if not errorlevel 1 (
    py -3.11 -m venv "%ENV%"
    goto created
)
python -c "import sys,tkinter; assert sys.version_info[:2] in [(3,11),(3,14)] and sys.maxsize>2**32" >nul 2>&1
if errorlevel 1 (
    echo Install standard 64-bit Python 3.11 or 3.14 with Tcl/Tk. See the startup guide.
    goto failed
)
python -m venv "%ENV%"
:created
if errorlevel 1 goto failed
:deps
"%ENV%\Scripts\python.exe" -c "import tkinter, torch, torchvision, PIL, ultralytics; assert ultralytics.__version__=='8.4.220'" >nul 2>&1
if not errorlevel 1 goto run
echo First run: downloading dependencies. Please keep this window open.
"%ENV%\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
:run
"%ENV%\Scripts\python.exe" demo.py %*
if not errorlevel 1 exit /b 0
:failed
echo Startup failed. Please send a screenshot of this window to the team leader.
pause
exit /b 1
