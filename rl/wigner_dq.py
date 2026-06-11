import dynamiqs as dq
import matplotlib.pyplot as plt
import torch
import numpy as np

from gkp_env import GKP_Env


def torch_ket_to_dq(psi_torch):
    state_np = psi_torch.detach().cpu().numpy()
    return dq.asqarray(state_np[:, None])


def torch_rho_to_dq(rho_torch, dims=None):
    state_np = rho_torch.detach().cpu().numpy()
    return dq.asqarray(state_np, dims=dims)


betas = np.linspace(0.05, 0.8, 7)
for beta in betas:
    env = GKP_Env(
        N=120,
        T=10,
        j_max=7,
        beta=beta,
        channel_gamma=0.1,
        channel_l_max=8,
    )

    # no loss
    psi0_osc = torch_ket_to_dq(
        env.coeffs0 / torch.linalg.norm(env.coeffs0, keepdim=True)
    )
    psi1_osc = torch_ket_to_dq(
        env.coeffs1 / torch.linalg.norm(env.coeffs1, keepdim=True)
    )

    # after loss channel
    rho0 = torch_rho_to_dq(env.rho0_reset, dims=(env.N, 2))
    rho1 = torch_rho_to_dq(env.rho1_reset, dims=(env.N, 2))

    rho0_osc = dq.ptrace(rho0, keep=0)
    rho1_osc = dq.ptrace(rho1, keep=0)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    dq.plot.wigner(psi0_osc, ax=axes[0, 0], xmax=6.0, npixels=201, colorbar=False)
    axes[0, 0].set_title(f"Pre-loss $|0_L>$, beta={env.beta}")

    dq.plot.wigner(psi1_osc, ax=axes[0, 1], xmax=6.0, npixels=201, colorbar=False)
    axes[0, 1].set_title(f"Pre-loss $|1_L>$, beta={env.beta}")

    dq.plot.wigner(rho0_osc, ax=axes[1, 0], xmax=6.0, npixels=201, colorbar=False)
    axes[1, 0].set_title(
        f"Post-loss $|0_L>$, beta={env.beta}, gamma={env.channel_gamma}"
    )

    dq.plot.wigner(rho1_osc, ax=axes[1, 1], xmax=6.0, npixels=201, colorbar=False)
    axes[1, 1].set_title(
        f"Post-loss $|1_L>$, beta={env.beta}, gamma={env.channel_gamma}"
    )

    plt.tight_layout()
    plt.savefig(f"figures/wigner/N={env.N}_beta={beta}_gamma={env.channel_gamma}.pdf")
