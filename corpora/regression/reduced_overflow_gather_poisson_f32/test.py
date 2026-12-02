"""Independent oracle: log density of `Poisson.(exp.(eta[sites]))`.

The closed form sum over cells of y eta - exp(eta) - lgamma(y + 1), in f64.
Once exp(eta) overflows the exact value is below the f64 range, so the oracle
returns -inf. An f32 executor rounds a value beyond the f32 range to -inf.
The frozen values agree with mpmath at 50 digits.
"""
import math

Y = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
SITE = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]
F32_MAX = 3.4028234663852886e38


def logdensity(eta) -> float:
    # Once a rate or the rate total leaves the f64 range, the value rounds to -inf.
    if max(eta) > math.log(1.7976931348623157e308):
        return -math.inf
    if math.isinf(sum(math.exp(eta[s]) for s in SITE)):
        return -math.inf
    value = math.fsum([y * eta[s] - math.lgamma(y + 1) for y, s in zip(Y, SITE)]
                      + [-math.exp(eta[s]) for s in SITE])
    return -math.inf if value < -F32_MAX else value


def oracle(point: dict) -> float:
    eta = point["eta"]
    return logdensity([float(e) for e in eta] if isinstance(eta, list) else [float(eta)])
