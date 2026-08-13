from pathlib import Path
import sys
import dynamiqs as dq
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.env import Env


def torch_ket_to_dq(psi_torch):
    state_np = psi_torch.detach().cpu().numpy()
    return dq.asqarray(state_np[:, None])


def torch_rho_to_dq(rho_torch, dims=None):
    state_np = rho_torch.detach().cpu().numpy()
    return dq.asqarray(state_np, dims=dims)


env = Env(
    N=40,
    T=5,
    j_max=7,
    beta=0.3,
    alpha_cat=2.5,
    encoding="cat",
    channel_gamma=0.0,
    channel_l_max=8,
    a_disp=0.0,
    eps_ancilla=0.0,
)
psi0_osc = torch_ket_to_dq(env.coeffs0 / torch.linalg.norm(env.coeffs0))

psi1_osc = torch_ket_to_dq(env.coeffs1 / torch.linalg.norm(env.coeffs1))
dq.plot.wigner(psi0_osc, xmax=5.0, npixels=401, colorbar=True)
dq.plot.wigner(psi1_osc, xmax=5.0, npixels=401, colorbar=True)
plt.show()
