import sys
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import time

from ppo_gkp import train

task_id = int(sys.argv[1])  # get the value of the $SLURM_ARRAY_TASK_ID

seed = int(torch.empty((), dtype=torch.int64).random_().item())

gammas = np.linspace(0, 0.1, 6)
betas = np.linspace(0.1, 0.8, 6)
# gammas = [0.0]
# betas = [0.3]
a_disp = 0.01

gamma = gammas[task_id]

os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots()
stats = []
for beta in betas:
    rewards, helstrom = train(beta=beta, channel_gamma=gamma, seed=seed, a_disp=a_disp)
    stats.append(
        f"gamma={gamma:.3f}, beta={beta:.3f}: max reward:{np.max(rewards):.4f} | helstrom bound:{helstrom:.4f}"
    )
    (line,) = ax.plot(rewards, label=f"beta={beta:.3f}", linewidth=0.8)
    ax.axhline(helstrom, linestyle=":", color=line.get_color())

ax.set_title(f"gamma={gamma:.3f}")
ax.set_xlabel("epoch")
ax.set_ylabel("reward")
ax.legend()
fig.savefig(
    f"figures/gamma_{gamma:.3f}_{time.strftime('%Y-%m-%d_%Hh%M',time.localtime())}.pdf",
    bbox_inches="tight",
)
plt.close(fig)

for s in stats:
    print(s)
