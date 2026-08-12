"""SLURM array job sweep."""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from .ppo_gkp import train

# Read the SLURM array index passed to the job.
task_id = int(sys.argv[1])

seed = int(torch.empty((), dtype=torch.int64).random_().item())

Ts = [8]  # feedback rounds, matches T in GKP_Env
beta = 0.3
gamma = 0.0
alphas = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
a_disp = 0.0

T = Ts[task_id]

os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots()
stats = []
for alpha in alphas:
    rewards, helstrom = train(
        beta=beta, alpha_cat=alpha, T=T, channel_gamma=gamma, seed=seed, a_disp=a_disp
    )
    stats.append(
        f"T={T}, beta={beta:.3f}: max reward:{np.max(rewards):.4f} | helstrom bound:{helstrom:.4f}"
    )
    (line,) = ax.plot(rewards, label=f"beta={beta:.3f}", linewidth=0.8)
    ax.axhline(helstrom, linestyle=":", color=line.get_color())

for s in stats:
    print(s)
