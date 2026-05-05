# CRE-Benchmark

> **Paper**: *When Aggregate Forecast Error Misguides Model Selection in Transition-Sensitive Forecasting*
>
> **Positioning**: NeurIPS 2026 Evaluations \& Datasets style evaluation-design paper

CRE-Benchmark is no longer framed as ``a new metric that finds a different winner.'' The central claim is:

> **Aggregate metrics are not neutral selectors.**
> They encode a low-transition-cost assumption, which can induce model-selection regret when deployments care disproportionately about regime transitions.

The repository now centers on:

- explicit deployment objective and selection regret,
- stable vs. transition error decomposition,
- absolute diagnostics (`transition_mae`, `excess_mae`),
- response-curve diagnostics (`peak_shock`, `recovery_area`),
- controlled synthetic shift experiments,
- `TFI` as an auxiliary amplification diagnostic rather than the main selector.

## What's New in This Revision

The new analysis layer lives in:

- `cre/metrics.py`
  Adds deployment objective analysis, selection regret, excess transition error, Peak Shock, and Recovery Area.
- `experiments/evaluation_design/run_selection_regret_analysis.py`
  Re-analyzes the real benchmark through operating-point regret sweeps.
- `experiments/evaluation_design/run_synthetic_regime_suite.py`
  Runs a controlled synthetic suite over level / variance / trend / seasonality shifts.
- `experiments/evaluation_design/generate_eandd_figures.py`
  Produces the revised paper figures.

The main result files are:

- `results/selection_regret_analysis.json`
- `results/synthetic_regime_suite.json`

## Core Thesis

We model deployment preferences as

\[
J_{\lambda,p}(f) = (1-p)L_{\text{stable}}(f) + \lambda p L_{\text{transition}}(f)
\]

and define the regret of selector `M` as

\[
R_M(\lambda,p) = J_{\lambda,p}(f_M) - \min_f J_{\lambda,p}(f)
\]

where:

- `p` is the expected transition share in deployment,
- `lambda` is the cost multiplier on transition errors,
- `f_M` is the model selected by evaluation criterion `M`.

This turns the paper into an evaluation-design study: different metrics support different deployment assumptions.

## Quick Start

### 1. Use the Included Results Artifacts

The repository already contains the real-benchmark intermediate results needed for the revised analysis. To regenerate the new JSON summaries and figures:

```bash
source .venv/bin/activate
python experiments/evaluation_design/run_selection_regret_analysis.py
python experiments/evaluation_design/run_synthetic_regime_suite.py
python experiments/evaluation_design/generate_eandd_figures.py
```

This writes:

- `results/selection_regret_analysis.json`
- `results/synthetic_regime_suite.json`
- revised figures under `paper/figures/`

### 2. Rebuild the Paper

```bash
cd paper
tectonic main.tex
```

## Real-Benchmark Highlights

Using the revised operating-point analysis on 21 equity series:

- Same-period aggregate MAE and TFI disagree on `21/21` equity tasks.
- Same-period aggregate MAE and absolute transition MAE disagree on `17` tasks, with `17/17` directional consistency.
- At the empirical aggregate-like operating point (`p ≈ 0.071`, `lambda = 1`), same-period aggregate MAE has the lowest mean normalized regret.
- At a transition-sensitive point (`p = 0.20`, `lambda = 8`), mean normalized regret is:
  - `0.0129` for same-period aggregate MAE
  - `0.0381` for standard holdout MAE
  - `0.0056` for transition MAE
- Transition MAE beats same-period aggregate MAE in `52/57` model subsets at that transition-sensitive point.

Cross-domain descriptive extension:

- Energy futures + electricity prices: `5/6` disagreements, `5/5` directional consistency among disagreements.

## Synthetic Suite Highlights

The synthetic suite is designed to answer:

> Under known shift families and known deployment utilities, which selector has the lowest regret?

It sweeps:

- shift type: level / variance / trend / seasonality,
- shift magnitude,
- transition duration,
- SNR,
- horizon/context ratio,
- deployment operating point `(p, lambda)`.

The main pattern:

- aggregate MAE dominates low-cost operating points,
- transition MAE dominates increasingly transition-sensitive operating points,
- the selector boundary depends on shift type,
- response-curve summaries separate acute and persistent failures better than Adaptation Lag.

## Project Structure

```text
cre-benchmark/
├── cre/
│   ├── metrics.py
│   ├── regime_detection.py
│   ├── splits.py
│   ├── standard_eval.py
│   └── bootstrap.py
├── experiments/
│   ├── evaluation_design/
│   │   ├── run_selection_regret_analysis.py
│   │   ├── run_synthetic_regime_suite.py
│   │   └── generate_eandd_figures.py
│   ├── layer1_static/
│   ├── robustness/
│   └── taxonomy/
├── models/
├── results/
├── paper/
└── run.sh
```

## Legacy Components

Older scripts and results remain in the repo because they produced the real-benchmark artifacts used by the new paper. Their role has changed:

- `TFI` remains useful as a diagnostic.
- `AL` is no longer a primary endpoint.
- failure taxonomy is no longer a main-text contribution.
- ``which model wins'' is no longer the narrative center.

## Citation

```bibtex
@inproceedings{cre2026,
  title={When Aggregate Forecast Error Misguides Model Selection in Transition-Sensitive Forecasting},
  author={Anonymous Author(s)},
  booktitle={Submitted to the NeurIPS 2026 Evaluations \& Datasets Track},
  year={2026},
  note={Anonymous submission}
}
```
