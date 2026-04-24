#!/bin/bash

# Track A — Full Pipeline with Output Capture
# This script runs the complete hallucination detection pipeline
# and saves all output to output.txt
#
# Usage: ./run_pipeline.sh [--no-selfcheck]
#
# Examples:
#   ./run_pipeline.sh                 # Full pipeline with SelfCheckGPT
#   ./run_pipeline.sh --no-selfcheck  # Fast pipeline without SelfCheckGPT

echo ""
echo "============================================================"
echo " Track A — Hallucination Detection Pipeline"
echo "============================================================"
echo ""
echo "Starting full experiment pipeline..."
echo "Output will be saved to: output.txt"
echo ""

# Run the script with arguments and capture output
python track_a.py "$@" 2>&1 | tee output.txt

echo ""
echo "============================================================"
echo " Pipeline completed!"
echo " Results saved to: output.txt"
echo "============================================================"
echo ""
