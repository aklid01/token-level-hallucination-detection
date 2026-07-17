# Dynamic Uncertainty-Aware Attribution for Hallucination Detection

A comprehensive NLP project for **token-level hallucination detection** using information-theoretic metrics and uncertainty-aware attribution. This work was developed for **CS F429: Natural Language Processing** (BITS Pilani Dubai) as a midsem assignment.

## Overview

This project implements a sophisticated hallucination detection system that leverages:

- **Information-theoretic metrics** (entropy, KL divergence, information gain)
- **Semantic uncertainty measures** (semantic entropy, confidence drop)
- **SelfCheckGPT baseline** integration
- **Machine learning ensembles** (Gradient Boosting Trees + Random Forests with soft voting)
- **Cross-domain transfer learning** and failure mode analysis

The system is built on **GPT-2** as the base language model and evaluated on the **RAGTruth** and **HaluEval** datasets.

## Key Features

- **Token-level hallucination classification** with per-token probability scores
- **6-metric attribution system**: Entropy, Information Gain, KL divergence, Confidence Drop, Semantic Entropy, and SelfCheckGPT scores
- **Incremental composite modeling** combining metrics progressively
- **Comprehensive experiments**:
  - Exp 1: Individual metric baseline evaluation
  - Exp 2: Incremental composite with voting ensemble
  - Exp 3: Temporal precedence analysis
  - Exp 4: Cross-domain transfer (HaluEval)
  - Exp 5: Hallucination type breakdown
  - Exp 6: Per-generator model performance
  - Exp 7: Failure mode analysis
  - Exp 8: SOTA gap analysis
- **Live demo mode** for unseen inputs
- **Robustness features**: RobustScaler for skewed class distributions, polynomial interaction features

## Installation

### Requirements

- **Python**: 3.13.7 (recommended and tested)
- **GPU**: Optional (CUDA GPU used automatically when available; CPU fallback supported)
- **RAM**: ≥16GB recommended

### Step 1: Clone/Setup Project

```bash
cd /path/to/project
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv .venv
.venv\Scripts\activate  # On Unix/Mac: source .venv/bin/activate
```

### Step 3: Install PyTorch (choose ONE)

Use the official selector for your platform: https://pytorch.org/get-started/locally/

- **CPU-only:**
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  ```
- **CUDA (e.g. CUDA 12.1 matching your driver):**
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cu121
  ```

Then install the rest of the package:
  ```bash
  pip install -e .
  ```

### Step 4: Verify Installation

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "from transformers import AutoTokenizer; print('Transformers OK')"
python -c "from sklearn.ensemble import RandomForestClassifier; print('scikit-learn OK')"
```

## Dependencies

| Package        | Version  | Purpose                                        |
| -------------- | -------- | ---------------------------------------------- |
| `torch`        | `2.13.0` | PyTorch backend for model inference            |
| `transformers` | `5.14.1` | Hugging Face model loading                     |
| `datasets`     | `5.0.0`  | HuggingFace Datasets (RAGTruth, HaluEval)      |
| `scikit-learn` | `1.9.0`  | ML classifiers (RF, GBT, Voting, scaling)      |
| `scipy`        | `1.18.0` | Statistical metrics (Spearman, Mann-Whitney U) |
| `matplotlib`   | `3.11.0` | Plotting and visualization                     |
| `numpy`        | `2.5.1`  | Numerical computations                         |
| `accelerate`   | `1.14.0` | Accelerate distributed/GPU execution backend   |

## Usage

### Quick Start with Helper Scripts

Two convenient helper scripts are provided for common use cases:

#### **Windows Users:**

1. **Full Pipeline** (with output saved to file):
   ```bash
   run_pipeline.bat
   ```
   Or without SelfCheckGPT (faster):
   ```bash
   run_pipeline.bat --no-selfcheck
   ```

2. **Interactive Demo** (prompts for input):
   ```bash
   run_demo.bat
   ```
   Or with command-line arguments:
   ```bash
   run_demo.bat --passage "Paris is the capital of France." --question "What is the capital of France?"
   ```

#### **Linux/Mac Users:**

1. **Full Pipeline**:
   ```bash
   chmod +x run_pipeline.sh
   ./run_pipeline.sh
   ```
   Or without SelfCheckGPT:
   ```bash
   ./run_pipeline.sh --no-selfcheck
   ```

2. **Interactive Demo**:
   ```bash
   chmod +x run_demo.sh
   ./run_demo.sh
   ```

---

### Manual Command-Line Usage

#### Basic Usage (Full Pipeline)

Run all 8 experiments with default settings:

```bash
python track_a.py
```

#### Quick Test (Subset Mode)

Test with smaller datasets for fast iteration (100 samples each):

```bash
python track_a.py --subset 100
```

#### Separate Train/Test Subsets

Use different sample sizes for training and testing:

```bash
python track_a.py --train-subset 500 --test-subset 200
```

#### Live Demo Mode

Run an interactive demo on custom input without full pipeline:

```bash
python track_a.py --demo
```

With custom passage and question:

```bash
python track_a.py --demo --passage "Paris is the capital of France." --question "What is the capital of France?"
```

#### Skip SelfCheckGPT (Fast Iteration)

Disable expensive SelfCheckGPT generation for quicker runs:

```bash
python track_a.py --no-selfcheck
```

#### Full Pipeline with Output Capture

Run pipeline and save all output to a file:

```bash
python track_a.py --no-selfcheck 2>&1 | tee output.txt
```

#### Clear Cache

Regenerate all cached data (useful if datasets updated):

```bash
python track_a.py --no-cache
```

#### Configure Base Model

Use a custom Hugging Face model instead of `gpt2`:

```bash
python track_a.py --model gpt2-medium
```

### Command-Line Arguments

```
--demo              Run live demo mode only (skip full pipeline)
--passage TEXT      Demo passage for hallucination detection
--question TEXT     Demo question for hallucination detection
--subset N          Use N samples for BOTH train and test (quick test)
--train-subset N    Use N samples for training only (test uses full 900)
--no-selfcheck      Skip SelfCheckGPT scoring (faster)
--no-cache          Ignore cached data, regenerate from scratch
--model NAME        Base language model name or path (default: gpt2)
```

## Project Structure

The project has been refactored into a structured, modular Python package:

```text
token-level-hallucination-detection/
├── pyproject.toml               # Build configuration & console script registration
├── requirements.txt             # Pinned package versions
├── README.md                    # Documentation
├── track_a.py                   # Legacy backwards-compatible entrypoint shim
├── data/
│   └── sample/                  # Offline fallback sample datasets (JSON)
├── results/                     # Metric dumps (JSON) and saved figures
├── src/
│   └── halludet/
│       ├── __init__.py
│       ├── config.py            # Device fallback, model name, sequence limit, seeding
│       ├── features.py          # Orchestrates metric calculation and caching
│       ├── reporting.py         # Standardizes JSON logging and plotting results
│       ├── cli.py               # Main CLI argparse handler
│       ├── data/
│       │   ├── __init__.py
│       │   ├── ragtruth.py      # blue-guardrails/ragtruth-plus-plus loader & offline fallback
│       │   ├── halueval.py      # pminervini/HaluEval loader & offline fallback
│       │   ├── tokens.py        # Character-span to token alignment, prompt templates
│       │   └── subsets.py       # Stratified evaluation subsetting
│       ├── models/
│       │   ├── __init__.py
│       │   ├── extractor.py     # ProbExtractor class
│       │   └── classifiers.py   # Scaler & ensemble classifiers (GBT, RF, Voting)
│       ├── metrics/
│       │   ├── __init__.py
│       │   ├── token_metrics.py # Entropy, Information Gain, KL divergence, Confidence Drop, Semantic Entropy
│       │   └── selfcheck.py     # SelfCheckGPT set-membership score
│       ├── evaluation/
│       │   ├── __init__.py
│       │   └── metrics.py       # statistical helpers (AUROC, CI, ECE, validation F1 tuning)
│       └── experiments/
│           ├── __init__.py
│           ├── composite.py     # Experiments 1 & 2 (composite ensembles)
│           ├── temporal.py      # Experiment 3 (temporal precedence plot)
│           ├── transfer.py      # Experiment 4 (cross-domain HaluEval evaluation)
│           ├── type_breakdown.py# Experiment 5 (type-specific classifiers)
│           ├── by_generator.py  # Experiment 6 (evaluation by LLM generator)
│           ├── failure_modes.py # Experiment 7 (failure category analysis)
│           └── sota_gap.py      # Experiment 8 (unsupervised vs SOTA comparative gap)
└── tests/                       # Unit tests suite (pytest)
    ├── test_token_metrics.py    # Shannon entropy and KL calculations
    ├── test_evaluation.py       # AUROC, ECE, bootstrap CIs, validation-tuned F1 bounds
    ├── test_token_labels.py     # Character-span to token offset mapping alignment
    └── test_cli_run.py          # End-to-end mocked CLI main execution test
```

## Metrics Explained

### 1. **Entropy** (Baseline 1)

Shannon entropy of the token probability distribution. Higher entropy → more uncertainty.

```
H(P) = -Σ p(x) log p(x)
```

### 2. **Information Gain** (Negated)

KL divergence between context-aware and context-free distributions. **Negated** because hallucinations show lower information gain.

```
IG = -KL(P_ctx || P_no_ctx)  [negation to align with hallucination signal]
```

### 3. **KL Divergence**

Symmetric KL divergence measuring distribution shift between with/without context.

### 4. **Confidence Drop**

Maximum probability drop from context-free to context-aware predictions.

### 5. **Semantic Entropy**

Clustering-based entropy using embedding similarity. Captures semantic rather than token-level uncertainty.

### 6. **SelfCheckGPT** (Baseline 2)

Generates multiple model samples and counts disagreement—baseline hallucination detection method.

## Model Configuration

- **Base Model**: Pinned to GPT-2 by default (configurable via `--model`)
- **Max Sequence Length**: 512 tokens
- **Device**: CUDA GPU automatically used if available; CPU fallback supported
- **Ensembles**:
  - **Gradient Boosting Trees**: 300 estimators, depth=4, LR=0.05
  - **Random Forest**: 300 estimators, depth=8, class_weight="balanced"
  - **Voting**: Soft probability averaging

## Output

The script produces console output with:

1. **Experiment 1 Results** (individual metrics)
   - AUROC, F1-score, Spearman ρ, ECE for each metric
   - 95% confidence intervals via bootstrap

2. **Experiment 2 Results** (incremental composite)
   - Row-by-row AUROC showing metric contribution
   - Final ensemble AUROC

3. **Experiments 3–8**
   - Temporal analysis, transfer learning, type breakdown, per-model performance, failure modes, SOTA gaps

4. **Demo Output** (if `--demo` flag used)
   - Real model-generated response
   - Per-token hallucination scores
   - Visualization of confidence signals

## Known Limitations

1. **Context Truncation**: MAX_LENGTH=512 may truncate long documents
2. **SelfCheckGPT Cost**: Multiple generation passes are computationally expensive (use `--no-selfcheck` to skip)
3. **Class Imbalance**: Hallucinations are rare (<5% of tokens); RobustScaler mitigates but skew remains

## Performance Notes

- **Full pipeline runtime**: ~2–4 hours on single GPU (depending on subset size); slower on CPU
- **Memory usage**: ~8–12GB VRAM with batch processing
- **Recommended**: Use `--subset 100` for quick testing, then full pipeline for final results

## Reproducibility

- **Random Seed**: Fixed at `SEED = 42` for NumPy, PyTorch, and sklearn
- **Caching**: Dataset features and labels cached to root directory
- **No-cache option**: `--no-cache` flag forces regeneration

## Troubleshooting

| Issue                    | Solution                                             |
| ------------------------ | ---------------------------------------------------- |
| `CUDA out of memory`     | Reduce `--subset` size or use `--no-selfcheck`       |
| `Dataset download fails` | Check internet connection; retry or use offline files|
| `Model loading slow`     | First run downloads model (~500MB); cached after     |
| `Import errors`          | Verify all packages installed: `pip list`            |

## References

- **RAGTruth Dataset**: Retrieval-Augmented Generation hallucination benchmark
- **HaluEval Dataset**: Comprehensive hallucination evaluation suite
- **SelfCheckGPT**: [Huang et al., 2023]
- **Information-Theoretic Metrics**: Foundation in uncertainty quantification literature

---

**Last Updated**: July 2026  
**Python Version**: 3.13.7  
**Status**: Complete with all 8 experiments and post-refactor enhancements
