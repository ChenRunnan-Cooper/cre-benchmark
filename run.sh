#!/usr/bin/env bash
# ============================================================
# CRE Benchmark -- Reproduction Script
# ============================================================
#
# Usage:
#   bash run.sh --quick              # Core result only (~30 min CPU)
#   bash run.sh --full               # All experiments (~4h CPU / ~1h GPU)
#   bash run.sh --full --device cuda # Use GPU
#
# --quick produces the revised paper's main analysis layer:
#   - 6-model unified analysis (legacy real-benchmark artifacts)
#   - same-period decomposition
#   - selection regret sweep
#   - revised figures
#
# --full additionally runs:
#   - robustness and cross-domain legacy experiments
#   - synthetic regime-shift suite
#   - response-diagnostic figures
#   - legacy AL/taxonomy analyses (no longer main-text endpoints)

set -euo pipefail

MODE="quick"
DEVICE="cpu"

while [[ $# -gt 0 ]]; do
    case $1 in
        --quick) MODE="quick"; shift ;;
        --full)  MODE="full"; shift ;;
        --device) DEVICE="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: bash run.sh [--quick|--full] [--device cpu|cuda]"
            echo "  --quick  Core financial result only (~30 min CPU)"
            echo "  --full   All experiments (~4h CPU / ~1h GPU)"
            exit 0 ;;
        *) echo "Unknown option: $1. Use --help for usage."; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================"
echo "CRE Benchmark Reproduction"
echo "Mode: $MODE | Device: $DEVICE"
echo "============================================================"

# --- Environment setup ---
if [ ! -d ".venv" ]; then
    echo "[setup] Creating virtual environment..."
    python3 -m venv .venv
fi
source .venv/bin/activate

echo "[setup] Installing dependencies..."
pip install -q -r requirements.txt
pip install -q -e .

mkdir -p results paper/figures

# ============================================================
# PHASE 1: Core Financial Analysis (always runs)
# ============================================================

echo ""
echo "=== Phase 1: Core Financial Analysis ==="

echo "[1/5] 4-model experiment (Chronos-Tiny, Chronos-Base, ARIMA, ETS)..."
python experiments/layer1_static/run_multi_stock.py --n_stocks 20

echo "[2/5] Per-stock analysis..."
python experiments/layer1_static/analyze_per_stock.py

echo "[3/5] Moirai experiment (21 stocks)..."
python experiments/layer1_static/run_moirai_experiment.py --n_stocks 20

echo "[4/5] PatchTST experiment (21 stocks)..."
python experiments/layer1_static/run_patchtst_experiment.py --n_stocks 20

echo "[5/7] Unified 6-model analysis..."
python experiments/layer1_static/run_unified_6model_analysis.py

echo "[6/7] Same-period decomposition..."
python experiments/robustness/run_same_period_analysis.py

echo "[7/7] Selection regret analysis + revised figures..."
python experiments/evaluation_design/run_selection_regret_analysis.py
python experiments/evaluation_design/generate_eandd_figures.py

echo ""
echo "=== Core result produced ==="
echo "  results/unified_6model_analysis.json"
echo "  results/selection_regret_analysis.json"
echo "  paper/figures/fig2_real_regret_surface.pdf"

if [ "$MODE" = "quick" ]; then
    echo ""
    echo "============================================================"
    echo "Quick reproduction complete."
    echo "Run 'bash run.sh --full' for all experiments."
    echo "============================================================"
    exit 0
fi

# ============================================================
# PHASE 2: Robustness Checks (--full only)
# ============================================================

echo ""
echo "=== Phase 2: Robustness Checks ==="

echo "[R1] VIX threshold sensitivity..."
python experiments/robustness/run_vix_sensitivity.py

echo "[R2] Alternative regime detection (PELT on volatility)..."
python experiments/robustness/run_alt_regime_validation.py

echo "[R3] Transition window sensitivity..."
python experiments/robustness/run_w_sweep.py

echo "[R4] Bootstrap CIs..."
python experiments/robustness/run_bootstrap_ci.py

echo "[R5] Selection stability (leave-one-asset-out)..."
python experiments/robustness/run_selection_stability.py

echo "[R6] Sector-clustered bootstrap + leave-one-sector-out..."
python experiments/robustness/run_independence_robustness.py

echo "[R7] RMSE sensitivity..."
python experiments/robustness/run_rmse_sensitivity.py

echo "[R8] Synthetic regime-shift suite..."
python experiments/evaluation_design/run_synthetic_regime_suite.py

# ============================================================
# PHASE 3: Cross-Domain Extension (--full only)
# ============================================================

echo ""
echo "=== Phase 3: Cross-Domain Extension ==="

echo "[E1] Energy commodity futures..."
python experiments/layer1_static/run_energy_experiment.py
python experiments/layer1_static/run_moirai_energy.py

echo "[E2] European electricity day-ahead prices..."
python experiments/layer1_static/run_electricity_experiment.py

# ============================================================
# PHASE 4: Supplementary Analyses (--full only)
# ============================================================

echo ""
echo "=== Phase 4: Supplementary Analyses ==="

echo "[S1] Legacy Adaptation Lag (6 models)..."
python experiments/layer1_static/run_al_analysis.py \
    --models chronos-t5-tiny chronos-t5-base moirai-small PatchTST arima ets \
    --device "$DEVICE"

echo "[S2] Legacy failure taxonomy..."
python experiments/taxonomy/run_taxonomy.py

echo "[S3] Revised E&D figures..."
python experiments/evaluation_design/generate_eandd_figures.py

echo "[S4] Legacy figure set..."
python experiments/generate_paper_figures.py

# ============================================================
# Done
# ============================================================

echo ""
echo "============================================================"
echo "Full reproduction complete."
echo ""
echo "Key results:"
echo "  results/selection_regret_analysis.json  -- Revised operating-point analysis"
echo "  results/synthetic_regime_suite.json     -- Controlled synthetic suite"
echo "  results/unified_6model_analysis.json    -- Legacy 6-model ranking artifacts"
echo "  results/independence_robustness.json    -- Sector-clustered bootstrap"
echo "  results/rmse_sensitivity.json           -- RMSE sensitivity"
echo "  results/alt_regime_validation.json      -- PELT regime robustness"
echo "  results/energy_experiment.json          -- Energy commodities"
echo "  results/electricity_experiment.json     -- European electricity"
echo "  results/al_analysis.json                -- Legacy Adaptation Lag"
echo ""
echo "Figures: paper/figures/"
echo "============================================================"
