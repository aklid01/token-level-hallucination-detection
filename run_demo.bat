@echo off
REM Track A — Interactive Demo Mode
REM This script runs the hallucination detection demo on custom inputs
REM
REM Usage: run_demo.bat [--passage "text"] [--question "text"]
REM
REM If no arguments provided, you will be prompted for input
REM
REM Examples:
REM   run_demo.bat
REM   run_demo.bat --passage "Paris is the capital of France." --question "What is the capital of France?"

setlocal enabledelayedexpansion

if "%~1"=="" (
    echo.
    echo ============================================================
    echo  Track A — Live Demo Mode (Interactive)
    echo ============================================================
    echo.
    
    set /p PASSAGE="Enter passage: "
    set /p QUESTION="Enter question: "
    
    if "!PASSAGE!"=="" (
        echo Error: Passage cannot be empty
        pause
        exit /b 1
    )
    if "!QUESTION!"=="" (
        echo Error: Question cannot be empty
        pause
        exit /b 1
    )
    
    echo.
    echo Running demo with your input...
    echo.
    
    python track_a.py --demo --no-selfcheck --passage "!PASSAGE!" --question "!QUESTION!"
) else (
    echo.
    echo ============================================================
    echo  Track A — Live Demo Mode
    echo ============================================================
    echo.
    python track_a.py --demo --no-selfcheck %*
)

echo.
pause
