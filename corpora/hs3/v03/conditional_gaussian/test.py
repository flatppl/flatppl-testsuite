"""A bounded Gaussian normalized at each row's covariate value."""

from math import erf, fsum, log, pi, sqrt


def oracle(binding: str, point: dict) -> float:
    assert binding == "L"
    sigma = 0.8
    terms = []
    for y, x in [(-0.2, 0.3), (0.5, 1.3), (0.4, -0.8)]:
        mean = point["bias"] + point["slope"] * y
        lo = (-2 - mean) / (sigma * sqrt(2))
        hi = (2 - mean) / (sigma * sqrt(2))
        mass = (erf(hi) - erf(lo)) / 2
        terms.append(-0.5 * ((x - mean) / sigma) ** 2 - log(sigma * sqrt(2 * pi) * mass))
    return fsum(terms)
