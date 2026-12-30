@echo off
setlocal
if not defined PESIS_PYTHON set "PESIS_PYTHON=%USERPROFILE%\anaconda3\envs\bayespesis\python.exe"
"%PESIS_PYTHON%" -B "%~dp0run.py" %*
exit /b %errorlevel%
