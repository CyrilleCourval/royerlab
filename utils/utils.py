import scipy.special as ss
import numpy as np


def roots_hermite(n):
    if n == 0:
        return np.array([])
    roots, _ = ss.roots_hermite(n)
    return roots


def sgn_hermite(x, roots, atol=1e-14):
    if np.any(np.isclose(roots, x, rtol=0, atol=atol)):
        return 0.0
    roots_count = 0
    for r in roots:
        if r < x:
            roots_count += 1

    if roots_count % 2 == 0:
        return +1.0
    else:
        return -1.0


def log_abs_hermite(x, n, roots, atol=1e-14):
    if np.any(np.isclose(roots, x, rtol=0, atol=atol)):
        return -np.inf
    return n * np.log(2.0) + np.sum(np.log(np.abs(x - roots)))


def gkp_coeff(n, j_min, j_max, beta, roots):
    j = np.arange(j_min, j_max + 1)
    x = 2.0 * j * np.sqrt(np.pi)
    sgn = np.array([sgn_hermite(xi, roots) for xi in x])
    logabs = np.array([log_abs_hermite(xi, n, roots) for xi in x])

    c0_n = np.where(
        sgn == 0.0,
        0.0,
        np.exp(-2.0 * np.pi * j**2)
        * sgn
        * np.exp(
            beta * n
            + logabs
            - 0.5 * (n * np.log(2.0) + ss.loggamma(n + 1.0) + 0.5 * np.log(np.pi))
        ),
    )
    return np.sum(c0_n)


def gkp_coeffs_n(n_max, j_min, j_max, beta):
    return np.array(
        [gkp_coeff(n, j_min, j_max, beta, roots_hermite(n)) for n in range(n_max + 1)]
    )


n = 4
beta = 1

print(gkp_coeffs_n(n, -3, 3, beta))
