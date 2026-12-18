@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0"
set "PYTHONUTF8=1"
set "PY=keyword\.venv311\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if "%~1"=="" goto usage
"%PY%" keyword\check_pipeline.py %*
goto done
:usage
echo 请把获准测试的视频拖到本文件上，或在命令行传入视频路径。
if not defined ROI_BATCH_TEST pause
popd
exit /b 2
:done
set "RESULT=%ERRORLEVEL%"
popd
if not defined ROI_BATCH_TEST pause
exit /b %RESULT%
