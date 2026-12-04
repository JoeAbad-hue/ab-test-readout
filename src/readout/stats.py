"""Statistics for a two-arm conversion test."""
from __future__ import annotations

import numpy as np
from scipy import stats


def srm_test(n_control: int, n_treatment: int, expected_share: float = 0.5) -> dict:
    total = n_control + n_treatment
    exp = [total * (1 - expected_share), total * expected_share]
    chi2, p = stats.chisquare([n_control, n_treatment], exp)
    return {"chi2": float(chi2), "p_value": float(p), "flag": bool(p < 0.001)}


def two_proportion(x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05) -> dict:
    p_c, p_t = x_c / n_c, x_t / n_t
    diff = p_t - p_c
    pooled = (x_c + x_t) / (n_c + n_t)
    se_pooled = np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    z = diff / se_pooled
    p = 2 * stats.norm.sf(abs(z))
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    zc = stats.norm.ppf(1 - alpha / 2)
    # relative lift CI by the delta method on log(p_t / p_c)
    se_log = np.sqrt((1 - p_t) / (n_t * p_t) + (1 - p_c) / (n_c * p_c))
    rel = p_t / p_c - 1
    rel_ci = (np.exp(np.log(p_t / p_c) - zc * se_log) - 1, np.exp(np.log(p_t / p_c) + zc * se_log) - 1)
    return {"p_control": p_c, "p_treatment": p_t, "abs_lift": diff,
            "abs_ci": (diff - zc * se, diff + zc * se), "rel_lift": rel, "rel_ci": rel_ci,
            "z": float(z), "p_value": float(p)}


def mde(n_per_arm: int, p_base: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest absolute lift detectable with the given sample."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * np.sqrt(2 * p_base * (1 - p_base) / n_per_arm))


def sample_size(p_base: float, abs_lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    p_bar = p_base + abs_lift / 2
    return int(np.ceil(2 * z**2 * p_bar * (1 - p_bar) / abs_lift**2))


def prob_treatment_better(x_c, n_c, x_t, n_t, draws: int = 200_000, seed: int = 0) -> float:
    """Beta(1,1) prior, posterior P(p_t > p_c)."""
    rng = np.random.default_rng(seed)
    c = rng.beta(1 + x_c, 1 + n_c - x_c, draws)
    t = rng.beta(1 + x_t, 1 + n_t - x_t, draws)
    return float((t > c).mean())
