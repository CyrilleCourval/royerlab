import dynamiqs as dq
import matplotlib.pyplot as plt
import numpy as np
import torch
from src.gkp_env import GKP_Env


def torch_ket_to_dq(psi_torch):
    state_np = psi_torch.detach().cpu().numpy()
    return dq.asqarray(state_np[:, None])


def torch_rho_to_dq(rho_torch, dims=None):
    state_np = rho_torch.detach().cpu().numpy()
    return dq.asqarray(state_np, dims=dims)


import matplotlib.pyplot as plt

betas = [0.15]

for beta in betas:
    env = GKP_Env(
        N=80,
        T=5,
        j_max=7,
        beta=beta,
        channel_gamma=0.0,
        channel_l_max=8,
        a_disp=0.0,
        eps_ancilla=0.0,
    )

    psi0_osc = torch_ket_to_dq(env.coeffs0 / torch.linalg.norm(env.coeffs0))

    psi1_osc = torch_ket_to_dq(env.coeffs1 / torch.linalg.norm(env.coeffs1))

    bg = "#f3eee8"

    # GKP 0
    fig = plt.figure(figsize=(6, 5), facecolor=bg)
    ax = plt.gca()
    ax.set_facecolor(bg)

    dq.plot.wigner(psi0_osc, xmax=5.0, npixels=401, colorbar=True)

    plt.tight_layout()
    plt.savefig(f"figures/wigner/GKP0_beta_{beta}.png", dpi=300, facecolor=bg)
    plt.close()

    # GKP 1
    fig = plt.figure(figsize=(6, 5), facecolor=bg)
    ax = plt.gca()
    ax.set_facecolor(bg)

    dq.plot.wigner(psi1_osc, xmax=5.0, npixels=401, colorbar=True)

    plt.tight_layout()
    plt.savefig(f"figures/wigner/GKP1_beta_{beta}.png", dpi=300, facecolor=bg)
    plt.close()
    # plt.savefig(f"figures/wigner/N={env.N}_beta={beta}_gamma={env.channel_gamma}.pdf")
