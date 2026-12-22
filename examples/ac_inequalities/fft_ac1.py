"""Start from random blocks and minimize a smooth convolution peak on a fixed grid."""

import time
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.optimize import Bounds, minimize

BUDGET_SECONDS = 1000.0
MAX_POINTS = 300_000
GRID_SIZE = 1024


class SearchDeadline(Exception):
    pass


def normalize_heights(heights):
    h = np.maximum(np.asarray(heights, dtype=np.float64), 0.0)
    if h.ndim != 1 or not h.size or not np.isfinite(h).all() or h.max() <= 0:
        return np.ones(128, dtype=np.float64)
    return h / h.max()


def fast_score(h):
    n = len(h)
    spectrum = rfft(h, next_fast_len(2 * n - 1))
    conv = irfft(spectrum * spectrum, next_fast_len(2 * n - 1))[:2 * n - 1]
    return float(2 * n * conv.max() / np.sum(h) ** 2)


def minimax_objective(h, context):
    """Smooth maximum of normalized convolution, with its analytic gradient."""
    if time.monotonic() >= context["deadline"]:
        raise SearchDeadline
    mass = float(h.sum())
    if mass <= 1e-100:
        return 1e10, -np.ones_like(h)
    n = len(h)
    spectrum = rfft(h, context["nfft"])
    conv = irfft(spectrum * spectrum, context["nfft"])[:2 * n - 1]
    scale = 2.0 * n / mass ** 2
    ratios = scale * conv
    peak = float(ratios.max())
    if np.isfinite(peak) and peak < context["score"]:
        context["score"], context["best"] = peak, h.copy()
    temperature = context["temperature"]
    weights = np.exp((ratios - peak) / temperature)
    weight_sum = float(weights.sum())
    weights /= weight_sum
    loss = peak + temperature * np.log(weight_sum)
    correlation = irfft(rfft(weights, context["nfft"]) * spectrum.conj(),
                        context["nfft"])[:n]
    gradient = 2.0 * scale * correlation - 2.0 * np.dot(weights, ratios) / mass
    return float(loss), gradient


def polish(h, deadline):
    x = normalize_heights(h)
    x /= x.mean()
    context = {"deadline": deadline, "nfft": next_fast_len(2 * len(x) - 1),
               "best": x.copy(), "score": fast_score(x)}
    try:
        for temperature in (1e-2, 1e-3, 1e-4, 1e-5):
            context["temperature"] = temperature
            result = minimize(minimax_objective, x, args=(context,), jac=True,
                              method="L-BFGS-B", bounds=Bounds(0.0, np.inf),
                              options={"maxiter": 450, "ftol": 1e-14})
            if np.isfinite(result.x).all() and result.x.max() > 0:
                x = result.x / result.x.mean()
    except SearchDeadline:
        pass
    return normalize_heights(context["best"]), context["score"]


def random_blocks(rng):
    """Choose independent widths and heights, then let every cell move freely."""
    cuts = np.sort(rng.choice(GRID_SIZE - 1, size=7, replace=False) + 1)
    widths = np.diff(np.r_[0, cuts, GRID_SIZE])
    return np.repeat(rng.lognormal(size=len(widths)), widths)


def propose_candidate(seed=42, budget_s=BUDGET_SECONDS, **kwargs):
    """Return the best measured candidate before the deadline, including the parent."""
    started = time.monotonic()
    budget = max(0.0, float(budget_s))
    deadline = started + max(0.0, budget - min(5.0, max(0.1, 0.03 * budget)))
    parent = np.asarray(globals().get("height_sequence_1", np.ones(128)), dtype=np.float64)
    if parent.ndim != 1 or not 1 <= len(parent) <= MAX_POINTS or not np.isfinite(parent).all():
        parent = np.ones(128)
    # Match the authoritative evaluator's clipping before applying scale invariance.
    best = normalize_heights(np.clip(parent, 0.0, 1000.0))
    best_score = fast_score(best)
    if time.monotonic() >= deadline:
        return best.tolist()

    # The sandbox calls us without arguments. Vary the stream with the supplied parent.
    rng = np.random.default_rng([seed, len(parent), int(np.clip(parent[0], 0, 1000) * 1e9)])
    if np.ptp(best) > 0:
        best, best_score = polish(best, deadline)

    restarts = 0
    while time.monotonic() + 0.05 < deadline:
        candidate, score = polish(random_blocks(rng), deadline)
        restarts += 1
        if score < best_score:
            best, best_score = candidate, score
            print(f"AC1 restart={restarts} score={best_score:.6f}", flush=True)
    print(f"AC1 restarts={restarts} n={len(best)} best={best_score:.6f}", flush=True)
    return best.tolist()
