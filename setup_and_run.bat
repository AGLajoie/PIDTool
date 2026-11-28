@echo off
setlocal enabledelayedexpansion

set "PROJECT_DIR=G:\My Drive\Services\LLM local\PID2DEXPI"
set "KMP_DUPLICATE_LIB_OK=TRUE"

echo [1/6] Navigating to project directory...
cd /d "%PROJECT_DIR%"
if errorlevel 1 (
    echo [ERROR] Could not access "%PROJECT_DIR%".
    pause
    exit /b 1
)

echo [2/6] Organizing folder layout and fixing any misplaced root .py files...
if not exist "config" mkdir "config"
if not exist "src\pid2graph" mkdir "src\pid2graph"
if not exist "tests" mkdir "tests"
if not exist "data" mkdir "data"
if not exist "outputs" mkdir "outputs"
if not exist "weights" mkdir "weights"

if not exist "src\pid2graph\__init__.py" type nul > "src\pid2graph\__init__.py"

for %%F in (cli.py types.py preprocess.py ocr.py detect.py train.py infer.py lines.py topology.py validate.py export.py eval.py) do (
    if exist "%%F" (
        echo Moving misplaced %%F into src\pid2graph\...
        move /Y "%%F" "src\pid2graph\%%F" >nul
    )
)
if exist "test_pipeline.py" move /Y "test_pipeline.py" "tests\test_pipeline.py" >nul

echo [3/6] Locating Python 3.11 and creating virtual environment (.venv)...
set "PY_CMD="
if exist "%LocalAppData%\Programs\Python\Python311\python.exe" (
    set "PY_CMD=%LocalAppData%\Programs\Python\Python311\python.exe"
) else if exist "C:\Python311\python.exe" (
    set "PY_CMD=C:\Python311\python.exe"
) else (
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3.11 -c "import sys" >nul 2>&1
        if not errorlevel 1 set "PY_CMD=py -3.11"
    )
)

if "%PY_CMD%"=="" (
    echo [WARN] Python 3.11 not found at standard paths. Falling back to default python...
    set "PY_CMD=python"
)

if not exist ".venv\Scripts\python.exe" (
    %PY_CMD% -I -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

call ".venv\Scripts\activate.bat"
python --version

echo [4/6] Upgrading pip and installing dependencies...
python -m pip install --upgrade pip
if exist "requirements.txt" (
    pip install -r requirements.txt
) else (
    pip install "numpy>=1.26.0,<2.0.0" opencv-python-headless scikit-image scipy networkx PyYAML pydantic pandas ultralytics easyocr pytesseract pytest
)

if exist "pyproject.toml" (
    pip install -e .
)

echo [5/6] Running unit tests (pytest)...
if exist "tests\test_pipeline.py" (
    pytest -v
) else (
    echo [SKIP] tests\test_pipeline.py not found yet.
)

echo [6/6] Processing all PNG files in data\...
if exist "data\sample_pid.png" del /Q "data\sample_pid.png"

set "FOUND_FILES=0"
for %%F in ("data\*.png") do (
    set /a FOUND_FILES+=1
    set "STEM=%%~nF"
    echo.
    echo [Converting !FOUND_FILES!] "%%F" -^> "outputs\!STEM!"
    pid2graph -v convert -i "%%F" -o "outputs\!STEM!" --no-model -c "config\config.yaml"
    if errorlevel 1 (
        echo [ERROR] Failed to convert "%%F".
        pause
        exit /b 1
    )
)

if "!FOUND_FILES!"=="0" (
    echo [WARN] No .png files found in "%PROJECT_DIR%\data\".
    echo        Place one or more P and ID PNG images into "%PROJECT_DIR%\data\" and re-run.
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo Done! Converted !FOUND_FILES! diagram(s) into "%PROJECT_DIR%\outputs\":
dir /b "outputs"
echo ============================================================================
echo.
pause