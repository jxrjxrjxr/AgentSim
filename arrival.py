"""Inter-arrival times for new sessions, in seconds."""


def constant_gap(rate):
    return 1.0 / rate


def poisson_gap(rate, rng):
    return rng.expovariate(rate)


def make_arrival_sampler(strategy, rate, rng):
    if strategy == "constant":
        return lambda: constant_gap(rate)
    if strategy == "poisson":
        return lambda: poisson_gap(rate, rng)
    raise ValueError(strategy)
