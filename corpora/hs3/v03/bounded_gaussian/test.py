"""Absolute Normal density divided by the probability of the observation range."""

from math import erf, log, pi, sqrt


def oracle(_binding: str, point: dict) -> float:
    mu = point["mu"]
    mass = (erf((1 - mu) / sqrt(2)) - erf(-mu / sqrt(2))) / 2
    return -0.5 * (log(2 * pi) + (0.25 - mu) ** 2) - log(mass)
