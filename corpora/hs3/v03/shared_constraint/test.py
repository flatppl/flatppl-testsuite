"""The shared Normal contributes once in the union, twice across separate pairs."""

from math import log, pi


def oracle(binding: str, point: dict) -> float:
    mu = point["mu"]

    def gaussian(x: float, sigma: float) -> float:
        return -0.5 * (log(2 * pi) + ((x - mu) / sigma) ** 2) - log(sigma)

    shared = gaussian(0.25, 1)
    repeats = 2 if binding == "independent_pairs" else 1
    return repeats * shared + gaussian(0.5, 1) + gaussian(-2, 2)
