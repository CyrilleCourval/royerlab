
import sys
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import time

from ppo_gkp import train

task_id = int(sys.argv[1]) #get the value of the $SLURM_ARRAY_TASK_ID

seed = int(torch.empty((), dtype=torch.int64).random_().item())

gammas = np.linspace(0.0, 0.09, 10)
betas = np.linspace(1, 10, 10)

gamma = gammas[task_id]

os.makedirs("figures",exist_ok=True)
fig, ax = plt.subplots()
for beta in betas:
    rewards, helstrom = train(beta=beta, channel_gamma=gamma, seed=seed)
    print(
        f"gamma={gamma:.3f}, beta={beta:.1f}: max reward:{np.max(rewards):.4f} | helstrom bound:{helstrom:.4f}"
    )
    line, = ax.plot(rewards, label=f"beta={beta:.1f}")
    ax.axhline(helstrom, linestyle=":", color=line.get_color())

ax.set_title(f"gamma={gamma:.3f}")
ax.set_xlabel("epoch")
ax.set_ylabel("reward")
ax.legend()
fig.savefig(f"figures/gamma_{gamma:.3f}.pdf", bbox_inches="tight")
plt.close(fig)
