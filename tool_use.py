"""Sampling subset of the supplied tool_use.py and latency_fit.py (2026-12-28).

Pass the session RNG through the entire call chain, including the shape < 1 case.
"""
import math

from fitted_params import NUMS, ORDER, PARAMS

_WEIGHTS = [NUMS[c] for c in ORDER]


def _gamma_sample_unit(a, rng):
    if a < 1.0:
        return _gamma_sample_unit(a + 1.0, rng) * (rng.random() ** (1.0 / a))
    d = a - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        x = rng.gauss(0.0, 1.0)
        v = (1.0 + c * x) ** 3
        if v <= 0.0:
            continue
        u = rng.random()
        if u < 1.0 - 0.0331 * x ** 4:
            return d * v
        if math.log(u) < 0.5 * x * x + d * (1.0 - v + math.log(v)):
            return d * v


def sample_mixture(par, rng):
    weights = [par[k] for k in range(0, len(par), 3)]
    total = sum(weights)
    r = rng.random() * total
    acc = 0.0
    for k in range(0, len(par), 3):
        acc += par[k]
        if r <= acc:
            return _gamma_sample_unit(par[k + 1], rng) * par[k + 2]
    k = len(par) - 3
    return _gamma_sample_unit(par[k + 1], rng) * par[k + 2]


def sample_category(rng):
    return rng.choices(ORDER, weights=_WEIGHTS, k=1)[0]


def sample_latency(category, rng):
    return sample_mixture(PARAMS[category], rng)


def sample_tool(rng):
    category = sample_category(rng)
    return category, sample_latency(category, rng)


def fixed_latency(seconds):
    return "fixed", seconds


def make_tool_sampler(strategy, seconds, rng):
    if strategy == "fixed":
        return lambda: fixed_latency(seconds)
    if strategy == "gamma":
        return lambda: sample_tool(rng)
    raise ValueError(strategy)
