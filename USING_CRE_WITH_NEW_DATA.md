# Using the CRE Framework with a New Dataset

This guide reflects the revised thesis of the project:

> CRE is not mainly about inventing a new leaderboard metric.
> It is about auditing how evaluation criteria behave under explicit deployment assumptions.

## 1. Prepare the Series

CRE expects a 1-D equally spaced series:

```python
import numpy as np

series = np.loadtxt("my_series.csv")
```

Requirements:

- no NaNs,
- enough history for `context_length + horizon`,
- clear regime annotations or a reasonable detector.

## 2. Define Regime Boundaries

The evaluation only needs a `RegimeResult`.

### Option A: known changepoints

```python
from cre.regime_detection import build_regime_result

regime_result = build_regime_result(
    changepoints=[500, 1200, 1800],
    series_length=len(series),
    window_half_width=10,
)
```

### Option B: exogenous indicator

```python
from cre.regime_detection import detect_regimes_vix_anchor, build_regime_result

changepoints = detect_regimes_vix_anchor(
    vix_series=my_indicator,
    threshold=25,
    min_regime_length=30,
)

regime_result = build_regime_result(
    changepoints=changepoints,
    series_length=len(series),
    window_half_width=10,
)
```

### Option C: data-driven detector

```python
from cre.regime_detection import detect_regimes_pelt, build_regime_result

changepoints = detect_regimes_pelt(
    rolling_volatility,
    cost="rbf",
    min_size=30,
)

regime_result = build_regime_result(
    changepoints=changepoints,
    series_length=len(series),
    window_half_width=10,
)
```

## 3. Wrap Your Forecaster

Any model only needs `predict(context, horizon)`.

```python
import numpy as np
from models.base import BaseForecaster

class MyForecaster(BaseForecaster):
    def __init__(self):
        super().__init__(name="my-forecaster", device="cpu")

    def predict(self, context: np.ndarray, horizon: int) -> np.ndarray:
        return my_predictions
```

## 4. Compute Stable and Transition Losses

Generate CRE windows:

```python
from cre.splits import generate_all_windows

windows = generate_all_windows(
    regime_result,
    series_length=len(series),
    context_length=128,
    horizon=5,
    stride=5,
)
```

Evaluate stable and transition windows:

```python
import numpy as np

stable_errors = []
transition_errors = []

for w in windows["cr_same"]:
    ctx = series[w.context_start:w.context_end]
    tgt = series[w.target_start:w.target_end]
    pred = model.predict(ctx, len(tgt))
    stable_errors.append(float(np.mean(np.abs(pred - tgt))))

for w in windows["cr_transition"]:
    ctx = series[w.context_start:w.context_end]
    tgt = series[w.target_start:w.target_end]
    pred = model.predict(ctx, len(tgt))
    transition_errors.append(float(np.mean(np.abs(pred - tgt))))
```

## 5. Report the Right Quantities

The revised CRE stack emphasizes:

- `stable_mae`
- `transition_mae`
- `excess_transition_error`
- `TFI` as a diagnostic
- optional response metrics (`peak_shock`, `recovery_area`)
- selection regret under explicit operating points

Example:

```python
import numpy as np
from cre.metrics import (
    compute_tfi,
    compute_excess_transition_error,
    compute_deployment_utility,
    compute_selection_regret,
)

stable_mae = float(np.mean(stable_errors))
transition_mae = float(np.mean(transition_errors))
tfi = compute_tfi(np.array(transition_errors), np.array(stable_errors))
excess = compute_excess_transition_error(
    np.array(transition_errors),
    np.array(stable_errors),
)

objective_value = compute_deployment_utility(
    stable_loss=stable_mae,
    transition_loss=transition_mae,
    transition_share=0.2,
    transition_cost=8.0,
)

# This corresponds to J_{lambda,p}(f) in the paper.
```

## 6. Compare Selectors, Not Just Raw Scores

Suppose you evaluated several models:

```python
per_model = {
    "A": {"stable_mae": 0.12, "transition_mae": 0.30, "same_period_mae": 0.14, "excess_mae": 0.18, "tfi": 2.5},
    "B": {"stable_mae": 0.16, "transition_mae": 0.20, "same_period_mae": 0.16, "excess_mae": 0.04, "tfi": 1.25},
}
```

Now evaluate which selector is better under an operating point:

```python
from cre.metrics import evaluate_metric_selector

aggregate_result = evaluate_metric_selector(
    per_model_metrics=per_model,
    selector_metric="same_period_mae",
    transition_share=0.2,
    transition_cost=8.0,
)

transition_result = evaluate_metric_selector(
    per_model_metrics=per_model,
    selector_metric="transition_mae",
    transition_share=0.2,
    transition_cost=8.0,
)
```

This is the core question of the revised paper:

> Which evaluation criterion minimizes deployment regret under the assumptions you actually care about?

## 7. Recommended Minimal Report

When adapting the CRE framework to a new domain, report at least:

1. stable-period error,
2. transition-period error,
3. one absolute transition diagnostic (`transition_mae` or `excess_mae`),
4. one explicit operating-point sweep over `(p, lambda)`,
5. TFI only as an auxiliary amplification diagnostic,
6. response-curve summaries when post-shift traces matter.

If you only publish a single aggregate metric, the main lesson of this repository is that you are also publishing a hidden deployment assumption.
