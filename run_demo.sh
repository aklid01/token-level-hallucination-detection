#!/bin/bash

# Track A — Interactive Demo Mode
# This script runs the hallucination detection demo on custom inputs
#
# Usage: ./run_demo.sh [--passage "text"] [--question "text"]
#
# If no arguments provided, you will be prompted for input
#
# Examples:
#   ./run_demo.sh
#   ./run_demo.sh --passage "Paris is the capital of France." --question "What is the capital of France?"

if [ $# -eq 0 ]; then
    echo ""
    echo "============================================================"
    echo " Track A — Live Demo Mode (Interactive)"
    echo "============================================================"
    echo ""
    
    read -p "Enter passage: " PASSAGE
    read -p "Enter question: " QUESTION
    
    if [ -z "$PASSAGE" ] || [ -z "$QUESTION" ]; then
        echo "Error: Passage and question cannot be empty"
        exit 1
    fi
    
    echo ""
    echo "Running demo with your input..."
    echo ""
    
    python track_a.py --demo --no-selfcheck --passage "$PASSAGE" --question "$QUESTION"
else
    echo ""
    echo "============================================================"
    echo " Track A — Live Demo Mode"
    echo "============================================================"
    echo ""
    python track_a.py --demo --no-selfcheck "$@"
fi

echo ""
