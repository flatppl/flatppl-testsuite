"""Two observed bin counts and two explicit auxiliary Poisson factors."""

from math import lgamma, log


def oracle(_binding: str, point: dict) -> float:
    # The scan keeps the three unconstrained systematics at nominal.
    assert point["syst1"] == point["syst2"] == point["syst3"] == 0
    mu, gamma0, gamma1 = point["mu"], point["mcstat_0"], point["mcstat_1"]
    counts_and_rates = (
        (122, 20 * mu + 100 * gamma0),
        (112, 10 * mu + 100 * gamma1),
        (400, 400 * gamma0),
        (100, 100 * gamma1),
    )
    return sum(
        count * log(rate) - rate - lgamma(count + 1) for count, rate in counts_and_rates
    )
