@echo off
rem LumaViewPro Navigator: starts the application for whichever Windows
rem account runs this (double-click it, or the "LumaViewPro Navigator"
rem shortcut). Each account has its own settings; the microscope's logs
rem are shared.
rem
rem It uses the Python environment beside it (.venv). Other accounts can
rem only run that after tools\setup_all_users.ps1 has been run once by the
rem account that owns this folder.
rem
rem   LumaViewPro.bat --check    only tests that it could start, and says so
rem
rem (No brackets around blocks of commands in here: the folder's name has
rem brackets in it, "Program Files (x86)", which end such a block early.)
setlocal
set "APP=%~dp0"
cd /d "%APP%"

if not exist "%APP%.venv\Scripts\python.exe" goto no_venv

"%APP%.venv\Scripts\python.exe" -c "import kivy" >nul 2>&1
if errorlevel 1 goto no_python

if /i "%~1"=="--check" goto check_ok

"%APP%.venv\Scripts\python.exe" "%APP%lumaviewpro.py" %*
if errorlevel 1 goto failed
goto end

:check_ok
echo LumaViewPro can be started from this account.
echo Folder: %APP%
goto end

:no_venv
echo LumaViewPro's Python environment (.venv) is missing from
echo %APP%
echo See CLAUDE.md, "Environment".
pause
exit /b 1

:no_python
echo LumaViewPro cannot be started from this Windows account:
echo its Python cannot be read or is incomplete.
echo.
echo The owner of this folder runs this once, then it works for everyone:
echo     powershell -ExecutionPolicy Bypass -File "%APP%tools\setup_all_users.ps1"
pause
exit /b 1

:failed
echo.
echo LumaViewPro ended with an error (see above, and the logs folder).
echo If it says the camera is opened by another client, LumaViewPro or
echo another camera program is still open, perhaps in another user's session.
pause
exit /b 1

:end
endlocal
