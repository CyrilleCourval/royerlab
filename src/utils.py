"""Utility functions for GKP and cat state coefficients."""

import numpy as np
import scipy.special as ss


def roots_hermite(n):
    """Compute roots of Hermite polynomial of degree n."""
    return ss.roots_hermite(n)[0] if n != 0 else np.array([])


def sgn_hermite(x, roots, atol=1e-14):
    """Compute sign of Hermite polynomial at x."""
    roots_count = np.sum(roots < x, -1)
    sgn = np.where(roots_count % 2 == 0, 1.0, -1.0)
    sgn[np.isclose(0, roots - x, rtol=0, atol=atol).any(-1)] = 0.0
    return sgn


def gkp_coeff_0(n, j_max, beta):
    """Compute n-th Fock coefficient of GKP |0> state."""
    j = np.arange(-j_max, j_max + 1)
    x = 2.0 * j * np.sqrt(np.pi)
    roots = roots_hermite(n)
    sgn = sgn_hermite(x[:, None], roots)
    logabs = n * np.log(2.0) + np.log(np.abs(x[:, None] - roots) + 1e-8).sum(-1)

    c0_n = (
        np.exp(-2.0 * np.pi * j**2)
        * sgn
        * np.exp(
            -beta * n
            + logabs
            - 0.5 * (n * np.log(2.0) + ss.loggamma(n + 1.0) + 0.5 * np.log(np.pi))
        )
    )

    return np.sum(c0_n)


def gkp_coeff_1(n, j_max, beta):
    """Compute n-th Fock coefficient of GKP |1> state."""
    j = np.arange(-j_max, j_max + 1)
    x = (2.0 * j + 1.0) * np.sqrt(np.pi)
    roots = roots_hermite(n)
    sgn = sgn_hermite(x[:, None], roots)
    logabs = n * np.log(2.0) + np.log(np.abs(x[:, None] - roots) + 1e-8).sum(-1)
    c1_n = (
        np.exp(-2.0 * np.pi * (j + 0.5) ** 2)
        * sgn
        * np.exp(
            -beta * n
            + logabs
            - 0.5 * (n * np.log(2.0) + ss.loggamma(n + 1.0) + 0.5 * np.log(np.pi))
        )
    )

    return np.sum(c1_n)


def gkp_coeffs_n_0(n_max, j_max, beta):
    """Compute Fock coefficients of GKP |0> state up to n_max."""
    return np.array([gkp_coeff_0(n, j_max, beta) for n in range(n_max + 1)])


def gkp_coeffs_n_1(n_max, j_max, beta):
    """Compute Fock coefficients of GKP |1> state up to n_max."""
    return np.array([gkp_coeff_1(n, j_max, beta) for n in range(n_max + 1)])


# <n|cat+>
def cat_coeffs_even(n_max, alpha):
    """Compute Fock coefficients of cat+ eigenstate."""
    n = np.arange(n_max + 1)
    exp_factor = np.exp(-0.5 * np.abs(alpha) ** 2)
    coeffs = (
        exp_factor * (alpha**n * (1 + (-1) ** n)) / np.exp(0.5 * ss.loggamma(n + 1))
    )
    return coeffs


# <n|cat->
def cat_coeffs_odd(n_max, alpha):
    """Compute Fock coefficients of cat- eigenstate."""
    n = np.arange(n_max + 1)
    exp_factor = np.exp(-0.5 * np.abs(alpha) ** 2)
    coeffs = (
        exp_factor * (alpha**n * (1 - (-1) ** n)) / np.exp(0.5 * ss.loggamma(n + 1))
    )
    return coeffs
