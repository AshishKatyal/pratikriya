@echo off
REM Double-click to start Pratikriya 2.0 (after installing it into .venv, see README)
cd /d "%~dp0"
call .venv\Scripts\activate
pratikriya
pause
