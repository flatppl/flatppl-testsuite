"""One Poisson count per named likelihood, with a common expected yield."""

from math import lgamma, log


def oracle(binding: str, point: dict) -> float:
    count = {"low": 2, "high": 10}[binding]
    rate = 5 * point["mu"]
    return count * log(rate) - rate - lgamma(count + 1)
