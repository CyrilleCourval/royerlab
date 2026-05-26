import torch
from tensordict import TensorDict, TensorDictBase

from torchrl.data import Composite, Unbounded
from torchrl.envs import (
    EnvBase,
)
from utils.utils import gkp_coeffs_n

"""
Goal : Minimize e_m = (p(0|1)+p(1|0))/2
p(j|1) = Tr[|j><j|\otimes I U(|0><0|\otimes|0_L><0_L|)U^\dag]
U is the transform to optimize

U = [ctrl_qubit displacement_osc Rotation_qubit] N times
Rotation in xy plane 

Ctrl D(beta) can be written as 
D(beta/2)*[|0><0|+|1><1|\otimes D(-beta/2)]
"""


def _step(self, tensordict):
    batch = tensordict.batch_size
    action = tensordict["action"]  # [..., 4] = [theta, phi, beta_real, beta_im]

    theta = torch.tanh(action[..., 0]) * torch.pi
    phi = torch.tanh(action[..., 1]) * torch.pi
    beta_re = action[..., 2]
    beta_im = action[..., 3]
    beta_re = beta_re[..., None, None]
    beta_im = beta_im[..., None, None]
    beta = beta_re + 1j * beta_im

    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)

    Rq = torch.zeros(*batch, 2, 2, dtype=torch.complex64, device=self.device)
    Rq[..., 0, 0] = c
    Rq[..., 1, 1] = c
    Rq[..., 0, 1] = -1j * torch.exp(-1j * phi) * s
    Rq[..., 1, 0] = -1j * torch.exp(1j * phi) * s

    I_osc = torch.eye(self.N, dtype=torch.complex64, device=self.device)
    I_qubit = torch.eye(2, dtype=torch.complex64, device=self.device)

    M1 = torch.exp(1j * 2**0.5 * beta_im / 2 * self.lambda_x) * I_osc
    M2 = torch.exp(-1j * 2**0.5 * beta_re / 2 * self.lambda_p) * I_osc

    M1_neg = torch.exp(1j * 2**0.5 * -beta_im / 2 * self.lambda_x) * I_osc
    M2_neg = torch.exp(-1j * 2**0.5 * -beta_re / 2 * self.lambda_p) * I_osc

    D_beta = self.Ux @ M1 @ self.U_dagxUp @ M2 @ self.Up.conj().mT  # D(beta/2)
    D_beta_neg = (
        self.Ux @ M1_neg @ self.U_dagxUp @ M2_neg @ self.Up.conj().mT
    )  # D(-beta/2)

    P0 = torch.zeros(2, 2, dtype=torch.complex64, device=self.device)
    P1 = torch.zeros(2, 2, dtype=torch.complex64, device=self.device)

    P0[0, 0] = 1.0
    P1[1, 1] = 1.0

    rot = torch.kron(I_osc, Rq)
    ctrl_D = torch.kron(D_beta, I_qubit) @ (
        torch.kron(I_osc, P0) + torch.kron(D_beta_neg, P1)
    )

    U = ctrl_D @ rot
