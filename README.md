# Track A — Dynamic Uncertainty-Aware Attribution for Hallucination Detection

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

- **Python**: 3.8 or higher
- **GPU**: NVIDIA GPU with CUDA support (code uses `cuda` device)
- **RAM**: ≥16GB recommended

### Step 1: Clone/Setup Project

```bash
cd /path/to/project
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip setuptools wheel
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers datasets scikit-learn scipy matplotlib numpy
```

### Step 4: Verify Installation

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "from transformers import AutoTokenizer; print('Transformers OK')"
python -c "from sklearn.ensemble import RandomForestClassifier; print('scikit-learn OK')"
```

## Dependencies

| Package        | Version | Purpose                                        |
| -------------- | ------- | ---------------------------------------------- |
| `torch`        | Latest  | PyTorch backend for GPT-2                      |
| `transformers` | Latest  | Hugging Face model loading (GPT-2)             |
| `datasets`     | Latest  | HuggingFace Datasets (RAGTruth, HaluEval)      |
| `scikit-learn` | Latest  | ML classifiers (RF, GBT, Voting, scaling)      |
| `scipy`        | Latest  | Statistical metrics (Spearman, Mann-Whitney U) |
| `matplotlib`   | Latest  | Plotting and visualization                     |
| `numpy`        | Latest  | Numerical computations                         |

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

### Command-Line Arguments

```
--demo              Run live demo mode only (skip full pipeline)
--passage TEXT      Demo passage for hallucination detection
--question TEXT     Demo question for hallucination detection
--subset N          Use N samples for BOTH train and test (quick test)
--train-subset N    Use N samples for training only
--test-subset N     Use N samples for testing only
--no-selfcheck      Skip SelfCheckGPT scoring (faster)
--no-cache          Ignore cached data, regenerate from scratch
```

## Project Structure

```
track_a.py                    # Main script with all 8 experiments
run_pipeline.bat              # Windows: Full pipeline with output capture
run_pipeline.sh               # Linux/Mac: Full pipeline with output capture
run_demo.bat                  # Windows: Interactive demo mode
run_demo.sh                   # Linux/Mac: Interactive demo mode
README.md                     # This file

Functions and Classes:
│   ├── DEVICE = "cuda"
│   ├── MODEL_NAME = "gpt2"
│   └── MAX_LENGTH = 512
│
├── Classifiers & Feature Engineering
│   ├── make_scaler()            → RobustScaler for skewed hallucination class
│   ├── add_interactions()       → Polynomial features (degree=2)
│   ├── make_main_clf()          → Voting ensemble (GBT + RF)
│   └── make_type_clf()          → Type-specific classifier
│
├── Data Loading
│   ├── load_ragtruth_hf()       → Load RAGTruth dataset
│   └── load_halueval_hf()       → Load HaluEval dataset
│
├── Token Processing
│   ├── build_token_labels()     → Align character-level labels to tokens
│   ├── build_prompt()           → Create context-aware prompts
│   └── ProbExtractor            → Extract token probabilities from GPT-2
│
├── Metric Calculations (6 metrics)
│   ├── metric_entropy()         → Shannon entropy of token distribution
│   ├── metric_information_gain()→ KL(P_ctx || P_no_ctx) [negated for hallucination]
│   ├── metric_kl_divergence()   → Symmetric KL divergence
│   ├── metric_confidence_drop() → Max probability drop
│   ├── metric_semantic_entropy()→ Semantic clustering with embeddings
│   └── selfcheck_score()        → SelfCheckGPT baseline
│
├── Evaluation Utilities
│   ├── auroc()                  → ROC-AUC score
│   ├── f1_at_best_threshold()   → Optimal F1 score
│   ├── spearman_rho()           → Spearman correlation
│   ├── ece()                    → Expected calibration error
│   ├── bootstrap_ci()           → 95% confidence intervals
│   └── eval_row()               → Comprehensive metric printout
│
├── Feature Extraction
│   └── extract_all_features()   → Extract all 6 metrics for dataset
│
├── Experiments (1–8)
│   ├── build_composite()        → Exp 1–2: Individual & composite metrics
│   ├── experiment_3_temporal()  → Exp 3: Temporal precedence
│   ├── experiment_4_transfer()  → Exp 4: Cross-domain transfer
│   ├── experiment_5_type_breakdown()     → Exp 5: Hallucination type analysis
│   ├── experiment_6_by_generator()       → Exp 6: Per-model performance
│   ├── experiment_7_failure_modes()      → Exp 7: Failure analysis
│   ├── experiment_8_sota_gap()           → Exp 8: SOTA comparison
│   └── demo_on_unseen_input()  → Demo mode handler
│
└── Main Entry Point
    └── main()                   → Orchestrates all experiments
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

- **Base Model**: GPT-2 (124M parameters)
- **Max Sequence Length**: 512 tokens
- **Device**: CUDA GPU (required)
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

1. **GPU Requirement**: Code uses `CUDA` device; CPU fallback not implemented
2. **Context Truncation**: MAX_LENGTH=512 may truncate long documents
3. **SelfCheckGPT Cost**: Multiple generation passes are computationally expensive (use `--no-selfcheck` to skip)
4. **Class Imbalance**: Hallucinations are rare (<5% of tokens); RobustScaler mitigates but skew remains

## Performance Notes

- **Full pipeline runtime**: ~2–4 hours on single GPU (depending on subset size)
- **Memory usage**: ~8–12GB VRAM with batch processing
- **Recommended**: Use `--subset 100` for quick testing, then full pipeline for final results

## Reproducibility

- **Random Seed**: Fixed at `SEED = 42` for NumPy, PyTorch, and sklearn
- **Caching**: Dataset features and labels cached to `.cache/` directory
- **No-cache option**: `--no-cache` flag forces regeneration

## Troubleshooting

| Issue                    | Solution                                             |
| ------------------------ | ---------------------------------------------------- |
| `CUDA out of memory`     | Reduce `--subset` size or use `--no-selfcheck`       |
| `Dataset download fails` | Check internet connection; retry or use `--no-cache` |
| `Model loading slow`     | First run downloads GPT-2 (~500MB); cached after     |
| `Import errors`          | Verify all packages installed: `pip list`            |

## References

- **RAGTruth Dataset**: Retrieval-Augmented Generation hallucination benchmark
- **HaluEval Dataset**: Comprehensive hallucination evaluation suite
- **SelfCheckGPT**: [Huang et al., 2023]
- **Information-Theoretic Metrics**: Foundation in uncertainty quantification literature

---

**Last Updated**: 2026  
**Python Version**: 3.8+  
**Status**: Complete with all 8 experiments
