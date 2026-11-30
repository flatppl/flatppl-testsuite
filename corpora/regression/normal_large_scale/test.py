"""Independent oracle: log density of `iid(Normal(mu, s), 4)` at y = [1e300, -1e300, 5e299, 1].

The closed form sum of -z^2/2 - log(s) - log(2 pi)/2 with z = (y - mu)/s, in
f64. The frozen values agree with mpmath at 50 digits.
"""
import math

Y = [1.0e300, -1.0e300, 5.0e299, 1.0]


def oracle(point: dict) -> float:
    mu, s = float(point["mu"]), float(point["s"])
    # z * z is inf once z^2 leaves the f64 range; the value then rounds to -inf.
    terms = [-0.5 * ((y - mu) / s) * ((y - mu) / s) for y in Y]
    if any(math.isinf(t) for t in terms):
        return -math.inf
    return math.fsum(terms + [-4 * math.log(s) - 2 * math.log(2 * math.pi)])
