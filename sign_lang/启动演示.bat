@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0.."
call "启动程序.bat" %*
