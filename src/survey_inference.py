"""Respondent-level inference for public files with final survey weights."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm


def respondent_se(influence: np.ndarray, waves: np.ndarray) -> np.ndarray:
    """Treat respondents as independent and center influences within each wave."""
    variance = 0.0
    for wave in np.unique(waves):
        values = influence[waves == wave]
        if len(values) < 2:
            raise ValueError('Variance estimation requires at least two respondents per wave')
        variance += len(values) * np.var(values, axis=0, ddof=1)
    return np.sqrt(variance)


def weighted_logit_summary(
    design: pd.DataFrame, y: np.ndarray, weights: np.ndarray, waves: np.ndarray,
):
    """Fit a weighted logit and linearize the coefficient estimating equations."""
    weights = np.asarray(weights, dtype=float)
    if not (np.isfinite(weights) & (weights > 0)).all():
        raise ValueError('Weighted logit requires finite positive survey weights')
    weights = weights / weights.mean()
    x = design.to_numpy(dtype=float)
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError('Weighted logit requires an identifiable coefficient design')
    fit = sm.GLM(y, design, family=sm.families.Binomial(), freq_weights=weights).fit()
    if not fit.converged or not np.isfinite(fit.params).all():
        raise ValueError('Weighted logit did not converge to finite coefficients')

    p = np.asarray(fit.fittedvalues)
    information = x.T @ ((weights * p * (1 - p))[:, None] * x)
    score = (weights * (y - p))[:, None] * x
    influence = np.linalg.solve(information, score.T).T
    se = respondent_se(influence, waves)
    coefficient = fit.params
    half_width = norm.ppf(0.975) * se
    summary = pd.DataFrame({
        'Coefficient': coefficient,
        'Std_Error': se,
        'p_value': 2 * norm.sf(np.abs(coefficient / se)),
        'CI_Low': coefficient - half_width,
        'CI_High': coefficient + half_width,
    })
    return fit, summary
