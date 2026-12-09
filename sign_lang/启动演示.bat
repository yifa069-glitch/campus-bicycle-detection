@echo off
setlocal
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"
set "ENV=.venv311"
set "RUN=%ENV%\Scripts\python.exe"
set "CHECK=import sys,struct,tkinter; assert sys.version_info[:2]==(3,11) and struct.calcsize('P')==8"
if exist "%RUN%" goto validate
py -3.11 -c "%CHECK%" >nul 2>&1
if errorlevel 1 goto try_path
py -3.11 -m venv "%ENV%"
if errorlevel 1 goto failed
goto validate
:try_path
python -c "%CHECK%" >nul 2>&1
if errorlevel 1 goto need311
python -m venv "%ENV%"
if errorlevel 1 goto failed
:validate
"%RUN%" -c "%CHECK%"
if errorlevel 1 goto need311
set "DEPS=import cv2, PIL, numpy, detect; from importlib.metadata import version; assert version('mediapipe')=='0.10.21' and version('opencv-contrib-python')=='4.11.0.86' and int(numpy.__version__.split('.')[0])==1"
"%RUN%" -c "%DEPS%" >nul 2>&1
if not errorlevel 1 goto start
"%RUN%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
"%RUN%" -c "%DEPS%"
if errorlevel 1 goto failed
:start
"%RUN%" demo.py %*
if errorlevel 1 goto failed
exit /b 0
:need311
echo Install 64-bit Python 3.11 with Tcl/Tk and pip, and extract into a fresh folder.
:failed
echo Startup failed. See README.md and the error above.
pause
exit /b 1
