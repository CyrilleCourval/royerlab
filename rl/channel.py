import torch
import math


class PhotonLossChannel:
    def __init__(self, gamma: float, l_max: int, N: int, I_qubit: torch.Tensor):
        device = I_qubit.device

        idx = torch.arange(1, N, device=device, dtype=torch.float64)
        a = torch.diag(torch.sqrt(idx), 1).to(torch.complex128)
        n = a.conj().mT @ a

        self.kraus = []
        for l in range(l_max + 1):
            term = (
                (gamma / ((1 - gamma) + 1e-8)) ** (l / 2)
                / math.sqrt(math.factorial(l))
                * (
                    torch.linalg.matrix_power(a, l)
                    @ torch.matrix_exp(math.log((1 - gamma) + 1e-8) / 2 * n)
                )
            )
            self.kraus.append(torch.kron(term, I_qubit))

    def __call__(self, rho: torch.Tensor) -> torch.Tensor:
        out = 0
        for k in self.kraus:
            out += k @ rho @ k.conj().mT
        return out
