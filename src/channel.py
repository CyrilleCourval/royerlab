"""Quantum error channels implementation."""

import numpy as np
import scipy as sp
import torch


# https://arxiv.org/pdf/1708.05010
class PhotonLossChannel:
    """Apply a photon-loss channel to the oscillator state."""

    def __init__(self, gamma: float, l_max: int, N: int, I_qubit: torch.Tensor):
        device = I_qubit.device

        idx = np.arange(1, N)
        a = np.diag(np.sqrt(idx), 1)

        l_ar = np.arange(l_max + 1)[:, None, None]
        pre_fact = (gamma ** (l_ar / 2)) / np.sqrt(sp.special.factorial(l_ar))
        central = np.array([np.linalg.matrix_power(a, l) for l in range(l_max + 1)])
        last = (1 - gamma) ** ((np.arange(N) - l_ar) / 2)
        self.kraus = torch.kron(
            torch.tensor(pre_fact * central * last, device=device), I_qubit
        )

    def __call__(self, rho: torch.Tensor) -> torch.Tensor:
        return torch.sum(self.kraus @ rho[..., None, :, :] @ self.kraus.conj().mT, -3)


# https://arxiv.org/pdf/1012.4266
class RandomDisplacementChannel:
    """Apply a random displacement to the oscillator state."""

    def __init__(
        self,
        a: float,
        N: int,
        I_qubit: torch.tensor,
        Ux: torch.tensor,
        Up: torch.tensor,
        lambda_p: torch.tensor,
        lambda_x: torch.tensor,
    ):
        self.I_qubit = I_qubit
        self.a = a
        self.N = N
        self.Ux = Ux
        self.Up = Up
        self.U_dagxUp = self.Ux.conj().mT @ self.Up
        self.lambda_p = lambda_p
        self.lambda_x = lambda_x
        self.I_osc = torch.eye(self.N, dtype=torch.complex128, device=I_qubit.device)

    def __call__(self, rho: torch.Tensor) -> torch.Tensor:
        q = np.random.normal(0, scale=np.sqrt(self.a / 2))
        p = np.random.normal(0, scale=np.sqrt(self.a / 2))
        M1 = torch.exp(1j * p * self.lambda_x) * self.I_osc
        M2 = torch.exp(-1j * q * self.lambda_p) * self.I_osc
        D = self.Ux @ M1 @ self.U_dagxUp @ M2 @ self.Up.conj().mT
        K = torch.kron(D, self.I_qubit)
        return K @ rho @ K.conj().mT
