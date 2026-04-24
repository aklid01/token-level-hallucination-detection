@echo off
REM Track A — Full Pipeline with Output Capture
REM This script runs the complete hallucination detection pipeline
REM and saves all output to output.txt
REM
REM Usage: run_pipeline.bat [--no-selfcheck]
REM
REM Examples:
REM   run_pipeline.bat                 # Full pipeline with SelfCheckGPT
REM   run_pipeline.bat --no-selfcheck  # Fast pipeline without SelfCheckGPT

setlocal enabledelayedexpansion

echo.
echo ============================================================
echo  Track A — Hallucination Detection Pipeline
echo ============================================================
echo.
echo Starting full experiment pipeline...
echo Output will be saved to: output.txt
echo.

REM Run the script with arguments and capture output
python track_a.py %* 2>&1 | tee output.txt

echo.
echo ============================================================
echo  Pipeline completed!
echo  Results saved to: output.txt
echo ============================================================
echo.

pause
