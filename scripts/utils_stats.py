"""
scripts/utils_stats.py

Bootstrap 95% confidence intervals for the cross-validated subject-level ROC-AUC,
shared by the clinical baseline (02), classical ML (03b) and DL (04b) analyses.

Predictions from different models (CV folds / random test sets) are never pooled:
participants are resampled *within* each fold, each fold's AUC is computed on its own
model's predictions, and the per-fold AUCs are averaged once per bootstrap replicate.
The CI is therefore a CI for the reported mean-over-folds AUC.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

N_BOOTSTRAP = 2000
CI_ALPHA    = 0.05
CI_SEED     = 42


def bootstrap_auc_ci(folds, n_boot: int = N_BOOTSTRAP, alpha: float = CI_ALPHA,
                     seed: int = CI_SEED) -> tuple[float, float, float]:
    """CI for the mean of per-fold subject-level AUCs.

    Parameters
    ----------
    folds : list of (subject_labels, subject_scores), one entry per model / CV fold,
        already aggregated to one row per subject.

    Returns (point, lower, upper); point is the mean AUC over folds with both classes.
    Resampling is stratified by label so every replicate keeps each fold's TB prevalence.
    """
    rng = np.random.default_rng(seed)
    prepared = []
    for labels, scores in folds:
        labels, scores = np.asarray(labels, float), np.asarray(scores, float)
        valid = ~np.isnan(labels) & ~np.isnan(scores)
        labels, scores = labels[valid], scores[valid]
        pos, neg = np.where(labels == 1)[0], np.where(labels == 0)[0]
        if len(pos) and len(neg):   # folds without both classes have no AUC
            prepared.append((labels, scores, pos, neg))
    if not prepared:
        return np.nan, np.nan, np.nan

    point = float(np.mean([roc_auc_score(y, s) for y, s, _, _ in prepared]))
    boot = np.empty(n_boot)
    for b in range(n_boot):
        fold_aucs = []
        for y, s, pos, neg in prepared:
            idx = np.concatenate([rng.choice(pos, len(pos), replace=True),
                                  rng.choice(neg, len(neg), replace=True)])
            fold_aucs.append(roc_auc_score(y[idx], s[idx]))
        boot[b] = np.mean(fold_aucs)   # average across folds, once per replicate
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def ci_annotations(ci_matrix: np.ndarray) -> np.ndarray:
    """Heatmap cell labels 'AUC (95% CI lo - hi)' from a (..., 3) [point, lo, hi] array."""
    annot = np.empty(ci_matrix.shape[:-1], dtype=object)
    for idx in np.ndindex(annot.shape):
        point, lo, hi = ci_matrix[idx]
        annot[idx] = "n/a" if np.isnan(point) else f"{point:.2f}\n(95% CI\n{lo:.2f} - {hi:.2f})"
    return annot
