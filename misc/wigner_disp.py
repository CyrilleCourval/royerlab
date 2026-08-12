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


def average_displaced_state(rho, channel, n_samples=100):
    rho_avg = torch.zeros_like(rho)
    for _ in range(n_samples):
        rho_avg += channel(rho)
    return rho_avg / n_samples


betas = [0.01]
for beta in betas:
    env = GKP_Env(
        N=60,
        T=10,
        j_max=7,
        beta=beta,
        channel_gamma=0,
        channel_l_max=8,
        a_disp=0.1,
    )

    psi0 = env.coeffs0 / torch.linalg.norm(env.coeffs0, keepdim=True)
    psi1 = env.coeffs1 / torch.linalg.norm(env.coeffs1, keepdim=True)

    psi0_osc = torch_ket_to_dq(psi0)
    psi1_osc = torch_ket_to_dq(psi1)

    rho0_clean = torch.kron(
        psi0[..., None] @ psi0[..., None].conj().mT,
        env.I_qubit,
    )
    rho1_clean = torch.kron(
        psi1[..., None] @ psi1[..., None].conj().mT,
        env.I_qubit,
    )

    rho0_disp = env.rand_disp_channel(rho0_clean)
    rho1_disp = env.rand_disp_channel(rho1_clean)

    rho0_avg = average_displaced_state(rho0_clean, env.rand_disp_channel, n_samples=200)
    rho1_avg = average_displaced_state(rho1_clean, env.rand_disp_channel, n_samples=200)

    rho0_osc = dq.ptrace(torch_rho_to_dq(rho0_clean, dims=(env.N, 2)), keep=0)
    rho0_disp_osc = dq.ptrace(torch_rho_to_dq(rho0_disp, dims=(env.N, 2)), keep=0)
    rho0_avg_osc = dq.ptrace(torch_rho_to_dq(rho0_avg, dims=(env.N, 2)), keep=0)

    rho1_osc = dq.ptrace(torch_rho_to_dq(rho1_clean, dims=(env.N, 2)), keep=0)
    rho1_disp_osc = dq.ptrace(torch_rho_to_dq(rho1_disp, dims=(env.N, 2)), keep=0)
    rho1_avg_osc = dq.ptrace(torch_rho_to_dq(rho1_avg, dims=(env.N, 2)), keep=0)

    fig, axes = plt.subplots(3, 2, figsize=(12, 15))

    dq.plot.wigner(psi0_osc, ax=axes[0, 0], xmax=6.0, npixels=201, colorbar=False)
    axes[0, 0].set_title(f"Pre-loss $|0_L>$, beta={env.beta}")
    axes[0, 0].grid(True)

    dq.plot.wigner(psi1_osc, ax=axes[0, 1], xmax=6.0, npixels=201, colorbar=False)
    axes[0, 1].set_title(f"Pre-loss $|1_L>$, beta={env.beta}")
    axes[0, 1].grid(True)

    dq.plot.wigner(rho0_disp_osc, ax=axes[1, 0], xmax=6.0, npixels=201, colorbar=False)
    axes[1, 0].set_title(f"Displaced sample $|0_L>$, a={env.a_disp}")
    axes[1, 0].grid(True)

    dq.plot.wigner(rho1_disp_osc, ax=axes[1, 1], xmax=6.0, npixels=201, colorbar=False)
    axes[1, 1].set_title(f"Displaced sample $|1_L>$, a={env.a_disp}")
    axes[1, 1].grid(True)

    dq.plot.wigner(rho0_avg_osc, ax=axes[2, 0], xmax=6.0, npixels=201, colorbar=False)
    axes[2, 0].set_title(f"Averaged displaced $|0_L>$, a={env.a_disp}")
    axes[2, 0].grid(True)

    dq.plot.wigner(rho1_avg_osc, ax=axes[2, 1], xmax=6.0, npixels=201, colorbar=False)
    axes[2, 1].set_title(f"Averaged displaced $|1_L>$, a={env.a_disp}")
    axes[2, 1].grid(True)

    plt.tight_layout()
    plt.savefig(f"figures/wigner/displacement_beta={env.beta}_a={env.a_disp}.pdf")
