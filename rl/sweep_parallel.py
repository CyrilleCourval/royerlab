
import sys
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import time

from ppo_gkp import train

int(sys.argv[1]) #get the value of the $SLURM_ARRAY_TASK_ID

seed = int(torch.empty((), dtype=torch.int64).random_().item())

gammas = np.linspace(0.0, 0.09, 10)
betas = np.linspace(1, 10, 10)

pairs = [(g, b) for g in gammas for b in betas]
gamma, beta = pairs[task_id]
stats = []

rewards, helstrom = train(beta=beta, channel_gamma=gamma, seed=seed)
print(
    f"gamma={gamma:.3f}, beta={beta:.1f}: max reward:{np.max(rewards):.4f} | helstrom bound:{helstrom:.4f}"
)
os.makedirs("figures",exist_ok=True)
fig, ax = plt.subplots()
ax.plot(rewards, label=f"beta={beta:.1f}")
ax.axhline(helstrom, linestyle=":", color=ax.get_lines()[-1].get_color())
ax.set_title(f"gamma={gamma:.3f},beta={beta:.1f}")
ax.set_xlabel("epoch")
ax.set_ylabel("rewrad")
axe.legend()
fig.savefig(
    f"figures/gamma_{gamma:.3f}_beta_{beta:.1f}.pdf",
    bbox_inches="tight",
)
plt.close(fig)
