@echo off
setlocal
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"
if not exist "runtime\python.exe" goto source
set "TCL_LIBRARY=%CD%\runtime\tcl\tcl8.6"
set "TK_LIBRARY=%CD%\runtime\tcl\tk8.6"
"runtime\python.exe" -B -X utf8 "sign_lang\demo.py" %*
goto done
:source
py -3.11 -c "import tkinter" >nul 2>&1
if errorlevel 1 goto usepath
py -3.11 -X utf8 "sign_lang\start.py" %*
goto done
:usepath
python -X utf8 "sign_lang\start.py" %*
:done
if not errorlevel 1 exit /b 0
echo Startup failed. See README.md and the message above.
pause
exit /b 1
