@echo off
rem LumaViewPro Navigator: starts the application for whichever Windows
rem account runs this (double-click it, or the "LumaViewPro Navigator"
rem shortcut). Each account has its own settings; the microscope's logs
rem and shading references are shared.
rem
rem It uses the Python environment beside it (.venv). Other accounts can
rem only run that after tools\setup_all_users.ps1 has been run once by the
rem account that owns this folder.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo LumaViewPro's Python environment ^(.venv^) is missing from
    echo %~dp0
    echo See CLAUDE.md, "Environment".
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -c "import kivy" >nul 2>&1
if errorlevel 1 (
    echo LumaViewPro cannot be started from this Windows account:
    echo its Python cannot be read or is incomplete.
    echo.
    echo The owner of this folder runs this once, then it works for everyone:
    echo     powershell -ExecutionPolicy Bypass -File "%~dp0tools\setup_all_users.ps1"
    pause
    exit /b 1
)

".venv\Scripts\python.exe" lumaviewpro.py %*
if errorlevel 1 (
    echo.
    echo LumaViewPro ended with an error ^(see above, and the logs folder^).
    echo If it says the camera is opened by another client, LumaViewPro or
    echo another camera program is still open, perhaps in another user's session.
    pause
)
endlocal
