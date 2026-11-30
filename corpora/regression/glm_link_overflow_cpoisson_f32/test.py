"""Independent oracle: log density of `hep.ContinuedPoisson.(exp.(eta))` at y = [0.0, 5.5, 100.0].

The closed form sum over cells of y eta - exp(eta) - lgamma(y + 1), in f64.
Once exp(eta) overflows the exact value is below the f64 range, so the oracle
returns -inf. An f32 executor rounds a value beyond the f32 range to -inf.
The frozen values agree with mpmath at 50 digits.
"""
import math

Y = [0.0, 5.5, 100.0]
F32_MAX = 3.4028234663852886e38


def logdensity(eta) -> float:
    if max(eta) > math.log(1.7976931348623157e308):
        return -math.inf
    value = math.fsum(y * e - math.exp(e) - math.lgamma(y + 1) for y, e in zip(Y, eta))
    return -math.inf if value < -F32_MAX else value


def oracle(point: dict) -> float:
    return logdensity([float(e) for e in point["eta"]])
