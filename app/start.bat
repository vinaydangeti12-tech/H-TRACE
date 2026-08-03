@echo off
setlocal EnableExtensions EnableDelayedExpansion
title H-TRACE - Demonstrator Launcher

REM ===========================================================================
REM  H-TRACE - one-click launcher for the demonstrator application (Windows)
REM
REM  Cold start, nothing installed:  just run this file.
REM    [1/6] verify Python 3.10+ and Node 18+
REM    [2/6] create the project-root .env from .env.example if missing
REM    [3/6] install the Python deps (into .venv unless they are already there)
REM    [4/6] install the npm deps (first run only)
REM    [5/6] start the Flask + SocketIO backend   -> http://localhost:8000
REM    [6/6] wait for it, then start Vite         -> http://localhost:5173
REM          and open the dashboard in the browser
REM
REM  The backend and the dashboard each open their own window; close those two
REM  windows to stop the demo. Pass --no-browser to skip opening the browser.
REM ===========================================================================

REM ---- paths ---------------------------------------------------------------
set "APP_DIR=%~dp0"
if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"
pushd "%APP_DIR%\.."
set "ROOT=%CD%"
popd

set "VENV_DIR=%ROOT%\.venv"
set "BACKEND_URL=http://127.0.0.1:8000"
set "HEALTH_URL=http://127.0.0.1:8000/api/scenario/status"
set "FRONTEND_URL=http://localhost:5173"

set "OPEN_BROWSER=1"
if /i "%~1"=="--no-browser" set "OPEN_BROWSER=0"

REM OneDrive rewrites file mtimes on Windows, which defeats Python's mtime-based
REM .pyc invalidation and can make the backend run stale compiled code.
set "PYTHONDONTWRITEBYTECODE=1"

set "HAVE_CURL="
where curl.exe >nul 2>&1
if not errorlevel 1 set "HAVE_CURL=1"

echo.
echo ============================================================
echo   H-TRACE - Neurosymbolic O-RAN Control
echo   AI Coordinator  +  ML Local Teams  +  Safety Gate
echo ============================================================
echo   Project root : %ROOT%
echo.

REM ===========================================================================
REM  [1/6] Prerequisites
REM ===========================================================================
echo [1/6] Checking prerequisites...

set "PY="
call :find_python python
if not defined PY call :find_python py -3
if not defined PY (
    echo.
    echo   [X] Python 3.10+ was not found on PATH.
    echo       Install it from https://www.python.org/downloads/ and make sure
    echo       "Add python.exe to PATH" is ticked, then run this file again.
    goto :fail
)
echo   [OK] Python !PY_VER!  ^(!PY!^)

node --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo   [X] Node.js was not found on PATH.
    echo       Install the LTS build from https://nodejs.org/ and run this again.
    goto :fail
)
for /f "delims=" %%v in ('node --version') do set "NODE_VER=%%v"
for /f "tokens=1 delims=." %%v in ("!NODE_VER!") do set "NODE_MAJOR=%%v"
set "NODE_MAJOR=!NODE_MAJOR:v=!"
if !NODE_MAJOR! LSS 18 (
    echo   [WARN] Node !NODE_VER! detected - Vite 5 needs Node 18 or newer.
    echo       The dashboard may fail to start. Upgrade from https://nodejs.org/
) else (
    echo   [OK] Node !NODE_VER!
)

REM ===========================================================================
REM  [2/6] Configuration and dataset
REM ===========================================================================
echo.
echo [2/6] Checking configuration...

if not exist "%ROOT%\.env" (
    if exist "%ROOT%\.env.example" (
        copy /y "%ROOT%\.env.example" "%ROOT%\.env" >nul
        echo   [i] Created .env from .env.example at the project root.
    ) else (
        echo   [WARN] Neither .env nor .env.example found at %ROOT%
    )
)

set "KEY_SET="
if exist "%ROOT%\.env" (
    for /f "usebackq eol=# tokens=1,* delims==" %%a in ("%ROOT%\.env") do (
        if /i "%%a"=="GOOGLE_API_KEY" if not "%%b"=="" set "KEY_SET=1"
    )
)
if defined KEY_SET (
    echo   [OK] GOOGLE_API_KEY is set - the Gemini Regional Coordinator is live.
) else (
    echo   [i] No GOOGLE_API_KEY in %ROOT%\.env - the demo still runs.
    echo       The Coordinator falls back to the deterministic keyword intent
    echo       mapper; the ML tiers and the Safety Gate are unaffected.
    echo       Free key: https://aistudio.google.com/apikey
)

if exist "%ROOT%\data\network_operator_KPIs_time_series_dataset\data_real\r1.txt" (
    echo   [OK] Zenodo KPI dataset found in data\
) else (
    echo   [WARN] KPI dataset missing under %ROOT%\data - the demo will fall
    echo       back to generated series. Get it from
    echo       https://doi.org/10.5281/zenodo.8147768
)

REM ===========================================================================
REM  [3/6] Python dependencies
REM ===========================================================================
echo.
echo [3/6] Checking Python dependencies...

if exist "%VENV_DIR%\Scripts\python.exe" set "PY=%VENV_DIR%\Scripts\python.exe"

call :have_deps "%PY%"
if not errorlevel 1 (
    echo   [OK] All backend packages already present - skipping install.
) else (
    if not exist "%VENV_DIR%\Scripts\python.exe" (
        echo   Creating a virtual environment in %VENV_DIR% ...
        "%PY%" -m venv "%VENV_DIR%"
        if errorlevel 1 (
            echo   [X] Could not create the virtual environment.
            goto :fail
        )
        set "PY=%VENV_DIR%\Scripts\python.exe"
    )
    echo   Installing packages - first run only, the torch download takes a few
    echo   minutes. Leave this window open.
    echo.
    "!PY!" -m pip install --upgrade pip --disable-pip-version-check --quiet
    "!PY!" -m pip install -r "%APP_DIR%\requirements.txt" --disable-pip-version-check
    if errorlevel 1 (
        echo.
        echo   [X] pip install failed - see the errors above.
        echo       If the error mentions "No such file or directory" on a long
        echo       torch path, the project sits too deep for Windows' 260-char
        echo       path limit: move it somewhere shorter, e.g. C:\H-TRACE.
        goto :fail
    )
    call :have_deps "!PY!"
    if errorlevel 1 (
        echo   [X] Packages still missing after the install.
        goto :fail
    )
    echo.
    echo   [OK] Python dependencies installed.
)

REM Drop stale bytecode so the backend cannot import a cached older module.
for /d /r "%APP_DIR%\server" %%d in (__pycache__) do if exist "%%d" rd /s /q "%%d"
for /d /r "%APP_DIR%\agents" %%d in (__pycache__) do if exist "%%d" rd /s /q "%%d"

REM ===========================================================================
REM  [4/6] Dashboard dependencies
REM ===========================================================================
echo.
echo [4/6] Checking dashboard dependencies...

if exist "%APP_DIR%\client\node_modules" (
    echo   [OK] node_modules present - skipping npm install.
) else (
    echo   Running npm install - first run only...
    echo.
    pushd "%APP_DIR%\client"
    call npm install
    popd
    if not exist "%APP_DIR%\client\node_modules" (
        echo   [X] npm install failed - see the errors above.
        goto :fail
    )
    echo.
    echo   [OK] Dashboard dependencies installed.
)

REM ===========================================================================
REM  [5/6] Backend
REM ===========================================================================
echo.
echo [5/6] Starting the backend on %BACKEND_URL% ...

call :http_ok "%HEALTH_URL%"
if not errorlevel 1 (
    echo   [i] A backend is already listening on port 8000 - reusing it.
) else (
    start "H-TRACE Backend (port 8000)" /D "%APP_DIR%\server" cmd /k "!PY!" -B app.py
    echo   Waiting for the API to come up ^(loads torch, sklearn and the ADK^)...
    call :wait_for "%HEALTH_URL%" 120
    if errorlevel 1 (
        echo.
        echo   [X] The backend did not answer within 120s.
        echo       Check the "H-TRACE Backend" window for the error, then rerun.
        goto :fail
    )
    echo.
    echo   [OK] Backend is up.
)

REM ===========================================================================
REM  [6/6] Dashboard
REM ===========================================================================
echo.
echo [6/6] Starting the dashboard on %FRONTEND_URL% ...

call :http_ok "%FRONTEND_URL%"
if not errorlevel 1 (
    echo   [i] Vite is already listening on port 5173 - reusing it.
) else (
    start "H-TRACE Dashboard (port 5173)" /D "%APP_DIR%\client" cmd /k npm run dev
    echo   Waiting for Vite...
    call :wait_for "%FRONTEND_URL%" 90
    if errorlevel 1 (
        echo.
        echo   [WARN] Vite did not answer within 90s - check the
        echo       "H-TRACE Dashboard" window. The backend is running regardless.
    ) else (
        echo.
        echo   [OK] Dashboard is up.
    )
)

if "%OPEN_BROWSER%"=="1" start "" "%FRONTEND_URL%"

echo.
echo ============================================================
echo   H-TRACE is running
echo.
echo   Dashboard   : %FRONTEND_URL%
echo   Backend API : %BACKEND_URL%
echo   ADK web UI  : run  "adk web"  inside  app\agents\
echo.
echo   Demo path   : Scenario control -^> Night / Festival / Self-Healing,
echo                 then watch the Safety-Gate verdicts and the timeline.
echo.
echo   To stop: close the "H-TRACE Backend" and "H-TRACE Dashboard" windows.
echo ============================================================
echo.
pause
endlocal
exit /b 0

REM ===========================================================================
REM  Subroutines
REM ===========================================================================

REM Set PY / PY_VER from the given launcher, but only if it is Python 3.10+.
REM The one-liners must not contain a single quote - for /f uses it as the
REM delimiter of the command it runs.
:find_python
if defined PY exit /b 0
%* -c "import sys;raise SystemExit(0 if sys.version_info[:2]>=(3,10) else 1)" >nul 2>&1
if errorlevel 1 exit /b 1
for /f "delims=" %%p in ('%* -c "import sys;print(sys.executable)"') do set "PY=%%p"
for /f "delims=" %%v in ('%* -c "import sys;print(sys.version.split()[0])"') do set "PY_VER=%%v"
exit /b 0

REM Exit 0 when every package the backend imports is importable by %1.
:have_deps
"%~1" -c "import importlib.util as u,sys;sys.exit(0 if all(u.find_spec(m) for m in ('flask','flask_cors','flask_socketio','dotenv','numpy','sklearn','torch','requests','google.adk','google.genai')) else 1)" >nul 2>&1
exit /b !errorlevel!

REM Exit 0 if %1 answers with an HTTP success status.
:http_ok
if defined HAVE_CURL (
    curl.exe -s -f -o nul --max-time 3 "%~1" >nul 2>&1
    exit /b !errorlevel!
)
powershell -NoProfile -Command "try{[void](Invoke-WebRequest -Uri '%~1' -UseBasicParsing -TimeoutSec 3);exit 0}catch{exit 1}" >nul 2>&1
exit /b !errorlevel!

REM Poll %1 once a second for up to %2 seconds. Exit 0 as soon as it answers.
:wait_for
set /a "_waited=0"
:wait_for_loop
call :http_ok "%~1"
if not errorlevel 1 exit /b 0
set /a "_waited+=1"
if !_waited! GEQ %~2 exit /b 1
<nul set /p "=."
REM ping, not timeout: timeout aborts when stdin is redirected.
ping -n 2 127.0.0.1 >nul 2>&1
goto :wait_for_loop

:fail
echo.
pause
endlocal
exit /b 1
