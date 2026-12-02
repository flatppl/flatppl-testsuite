"""Weighted Normal shape and one count factor per present channel."""

from math import lgamma, log, pi


def oracle(binding: str, point: dict) -> float:
    nu = point["nu"]
    if binding == "inline_zero":
        return -nu
    mu = point["mu"]
    weight_sum = 1.75
    shape = -0.5 * (
        1.25 * (-0.5 - mu) ** 2 + 0.5 * (1 - mu) ** 2 + weight_sum * log(2 * pi)
    )
    count = weight_sum * log(nu) - nu - lgamma(weight_sum + 1)
    empty_channel = -nu if binding == "present_zero" else 0
    return shape + count + empty_channel
