import scipy.special as ss
import numpy as np


def roots_hermite(n):
    roots, _ = ss.roots_hermite(n)
    return roots


def sgn_hermite(x, roots):
    roots_count = 0
    for r in roots:
        if np.isclose(r, x):
            return 0.0
        elif r < x:
            roots_count += 1
    if roots_count % 2 == 0:
        sgn = +1.0
    else:
        sgn = -1.0
    return sgn


def log_abs_hermite(x, n, roots):
    return n * np.log(2.0) * np.sum(np.log(np.abs(x - roots)))


def gkp_coeff(n, j, beta, roots):
    x = 2.0 * j * np.sqrt(np.pi)
    sgn = sgn_hermite(x, roots)
    if sgn == 0.0:
        return 0.0
    logabs = log_abs_hermite(x, n, roots)
    c_0 = (
        np.exp(-2.0 * np.pi * j**2)
        * sgn
        * np.exp(
            beta * n
            + logabs
            - 0.5 * (n * np.log(2.0) + ss.loggamma(n + 1.0) + 0.5 * np.log(np.pi))
        )
    )
    return c_0


print(gkp_coeff(10, 1, 1, 1))
