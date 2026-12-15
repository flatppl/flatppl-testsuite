"""One Gaussian response normalized over the observed axis of each fit."""

from math import erf, log, pi, sqrt


def oracle(binding: str, point: dict) -> float:
    if binding == "given_reading":
        x, mu, low, high = 0.25, point["signal"], 0, 4
    elif binding == "given_signal":
        x, mu, low, high = 1.5, point["reading"], -1, 2
    else:
        raise ValueError(binding)
    mass = (erf((high - mu) / sqrt(2)) - erf((low - mu) / sqrt(2))) / 2
    return -0.5 * (log(2 * pi) + (x - mu) ** 2) - log(mass)
