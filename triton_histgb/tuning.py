"""Floor-first hyperparameter tuning for the triton-histgb judges.

`tune` runs a small grid search with participant-held-out cross-
validation (GroupKFold when `groups` is given) and scores each
configuration by its **floor** -- the worst group's held-out
accuracy -- by default. That is this library's doctrine: a judge is
only as good as its worst participant, so the tuner optimizes the
worst group first and reports the pooled number second. 'pooled'
(overall accuracy) and 'balanced' (balanced accuracy) are selectable
for comparison, but 'floor' is the default and the recommended
scoring.

All fits run with deterministic=True by default (CUDA backend), so
configurations are compared bit-for-bit, not against fit noise.

The default grid is small and informed by the v5 enlarged exam
(RESULTS_CUDA_V5.md): lambda in {0.1, 1, 10} barely moves the score,
min_child_weight is the dangerous axis -- on sparse wide matrices
(token-count features) mcw >= 20 collapsed pooled accuracy to chance
-- so the default grid keeps mcw in {1, 5} and `tune` warns when a
user grid combines mcw >= 20 with a sparse-wide matrix.
"""

import inspect
import itertools
import warnings

import numpy as np

__all__ = ["tune", "TuneResult", "DEFAULT_PARAM_GRID"]

#: v5-informed default grid (24 configurations). Keys use the
#: estimator surface; 'reg_lambda' is accepted as an alias of the
#: estimators' 'l2_regularization' parameter.
DEFAULT_PARAM_GRID = {
    "reg_lambda": [0.1, 1.0, 10.0],
    "min_child_weight": [1, 5],
    "learning_rate": [0.05, 0.1],
    "max_iter": [200, 300],
}

_PARAM_ALIASES = {"reg_lambda": "l2_regularization"}


class TuneResult:
    """Result of `tune`: the winning configuration and the full table.

    Attributes
    ----------
    best_params_ : dict
        Winning hyperparameters (estimator parameter names).
    best_score_ : float
        The winning configuration's mean CV score under the chosen
        `scoring`.
    cv_results_ : list of dict
        One row per evaluated configuration, sorted by score
        (descending), with keys: 'params', 'floor' (mean worst-group
        accuracy), 'q1' (mean 25th percentile of group accuracies),
        'pooled' (mean overall accuracy), 'balanced', 'score' (the
        selection metric), 'n_fits'.
    best_estimator_ : estimator
        The winning configuration refit on all of (X, y).
    scoring : str
        The scoring the search optimized.
    """

    def __init__(self, best_params_, best_score_, cv_results_,
                 best_estimator_, scoring):
        self.best_params_ = best_params_
        self.best_score_ = best_score_
        self.cv_results_ = cv_results_
        self.best_estimator_ = best_estimator_
        self.scoring = scoring

    def __repr__(self):
        return (f"TuneResult(scoring={self.scoring!r}, "
                f"best_score_={self.best_score_:.4f}, "
                f"best_params_={self.best_params_!r}, "
                f"n_configs={len(self.cv_results_)})")


def _density(X):
    """Fraction of nonzero entries; works for ndarrays and scipy sparse."""
    if hasattr(X, "nnz") and hasattr(X, "shape"):  # scipy sparse
        n = int(np.prod(X.shape))
        return float(X.nnz) / max(n, 1)
    X = np.asarray(X)
    return float(np.count_nonzero(X)) / max(X.size, 1)


def _group_stats(y_true, y_pred, fold_groups):
    """(floor, q1, pooled, balanced) for one held-out fold.

    Groups define the floor; without groups the classes stand in for
    groups (worst-class accuracy), so 'floor' stays meaningful.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    pooled = float(np.mean(y_true == y_pred))
    if fold_groups is None:
        fold_groups = y_true
    accs = []
    for g in np.unique(fold_groups):
        m = fold_groups == g
        if m.any():
            accs.append(float(np.mean(y_true[m] == y_pred[m])))
    accs = np.asarray(accs)
    floor = float(accs.min())
    q1 = float(np.percentile(accs, 25))
    recalls = []
    for c in np.unique(y_true):
        m = y_true == c
        recalls.append(float(np.mean(y_pred[m] == c)))
    balanced = float(np.mean(recalls))
    return floor, q1, pooled, balanced


def _resolve_backend(estimator):
    """Return (kind, class): kind is 'cuda' or 'triton'."""
    from triton_histgb import GPUHistGB, GPUHistGBCuda

    if estimator is None or (isinstance(estimator, str)
                             and estimator.lower() == "cuda"):
        if GPUHistGBCuda is not None:
            return "cuda", GPUHistGBCuda
        warnings.warn("GPUHistGBCuda unavailable; falling back to the "
                      "Triton judge (GPUHistGB).")
        return "triton", GPUHistGB
    if isinstance(estimator, str):
        if estimator.lower() == "triton":
            return "triton", GPUHistGB
        raise ValueError(f"unknown estimator {estimator!r}; "
                         "use 'cuda', 'triton', or an estimator class")
    return "custom", estimator


def _effective_params(cls, params):
    """Map grid params onto the estimator's constructor: resolve the
    reg_lambda alias and drop parameters the constructor does not
    accept (e.g. min_child_weight for the Triton judge)."""
    accepted = set(inspect.signature(cls.__init__).parameters)
    out = {}
    for k, v in params.items():
        k = _PARAM_ALIASES.get(k, k)
        if k in accepted:
            out[k] = v
    return out


def tune(X, y, groups=None, mode="optimized", param_grid=None, cv=5,
         scoring="floor", deterministic=True, shard_devices=None,
         estimator=None):
    """Grid-search judge hyperparameters, floor first.

    Parameters
    ----------
    X, y : array-like
        Training matrix and labels.
    groups : array-like, optional
        Group (e.g. participant) id per row. When given, CV is
        GroupKFold -- every fold holds out whole participants -- and
        the floor is the worst held-out participant's accuracy.
        Without groups, KFold is used and the floor is the worst
        class's accuracy.
    mode : str
        'optimized' (default) or 'faithful' -- CUDA backend only.
    param_grid : dict, optional
        Parameter name -> list of values. Names follow the estimator
        surface ('reg_lambda' is an alias of 'l2_regularization').
        Defaults to DEFAULT_PARAM_GRID (24 configurations).
    cv : int
        Number of CV folds (capped at the number of groups).
    scoring : str
        Selection metric: 'floor' (default -- worst group first, this
        library's doctrine), 'pooled', or 'balanced'.
    deterministic : bool
        CUDA backend: fit deterministically so configurations are
        comparable bit-for-bit (default True).
    shard_devices : list of str, optional
        CUDA backend, optimized mode: split classes across GPUs.
    estimator : 'cuda', 'triton', estimator class, or None
        Backend to tune. None (default) picks the compiled-CUDA judge
        when available, else the Triton judge.

    Returns
    -------
    TuneResult
        With best_params_, best_score_, cv_results_ (per-config
        floor/Q1/pooled table) and best_estimator_ refit on all data.
    """
    if scoring not in ("floor", "pooled", "balanced"):
        raise ValueError(f"scoring must be 'floor', 'pooled' or "
                         f"'balanced', got {scoring!r}")
    from sklearn.model_selection import GroupKFold, KFold

    X = np.asarray(X)
    y = np.asarray(y)
    groups = None if groups is None else np.asarray(groups)
    grid = dict(DEFAULT_PARAM_GRID if param_grid is None else param_grid)

    # v5 guard: min_child_weight >= 20 on a sparse-wide matrix
    # collapsed pooled accuracy to chance (RESULTS_CUDA_V5.md). Warn
    # plainly; do not refuse -- narrow dense matrices tolerate it.
    mcw_values = grid.get("min_child_weight", [])
    if mcw_values and max(mcw_values) >= 20 and _density(X) < 0.05:
        warnings.warn(
            "sparse-wide matrix (density < 5%) with min_child_weight "
            ">= 20 in the grid: in the v5 exam this collapsed pooled "
            "accuracy to chance on wide token matrices (the hessian "
            "floor blocks nearly every split on rare features). "
            "Proceeding, but expect the high-mcw configurations to "
            "score at chance.", UserWarning, stacklevel=2)

    kind, cls = _resolve_backend(estimator)

    base = {}
    if kind == "cuda":
        base = {"mode": mode, "deterministic": deterministic,
                "shard_devices": shard_devices}

    keys = sorted(grid)
    configs, seen = [], set()
    for values in itertools.product(*(grid[k] for k in keys)):
        raw = dict(zip(keys, values))
        eff = _effective_params(cls, {**raw})
        key = tuple(sorted(eff.items()))
        if key not in seen:
            seen.add(key)
            configs.append((raw, eff))

    if groups is not None:
        n_groups = len(np.unique(groups))
        if cv > n_groups:
            warnings.warn(f"cv={cv} exceeds the {n_groups} groups; "
                          f"using cv={n_groups}.")
            cv = n_groups
        splitter = GroupKFold(n_splits=cv)
        splits = splitter.split(X, y, groups)
    else:
        splitter = KFold(n_splits=cv, shuffle=True, random_state=0)
        splits = splitter.split(X, y)
    splits = list(splits)

    rows = []
    for raw, eff in configs:
        fold_stats = []
        for tr, te in splits:
            est = cls(**{**base, **eff})
            est.fit(X[tr], y[tr])
            pred = est.predict(X[te])
            fold_groups = None if groups is None else groups[te]
            fold_stats.append(_group_stats(y[te], pred, fold_groups))
        arr = np.asarray(fold_stats)  # (cv, 4): floor, q1, pooled, balanced
        means = arr.mean(axis=0)
        row = {
            "params": dict(eff),
            "floor": float(means[0]),
            "q1": float(means[1]),
            "pooled": float(means[2]),
            "balanced": float(means[3]),
            "n_fits": len(splits),
        }
        row["score"] = row[scoring]
        rows.append(row)

    rows.sort(key=lambda r: r["score"], reverse=True)
    best = rows[0]
    best_estimator = cls(**{**base, **best["params"]})
    best_estimator.fit(X, y)
    return TuneResult(best_params_=dict(best["params"]),
                      best_score_=float(best["score"]),
                      cv_results_=rows,
                      best_estimator_=best_estimator,
                      scoring=scoring)
