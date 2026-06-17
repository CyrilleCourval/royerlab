import sys
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import time

from ppo_gkp import train

task_id = int(sys.argv[1])  # get the value of the $SLURM_ARRAY_TASK_ID

seed = int(torch.empty((), dtype=torch.int64).random_().item())

a_disps = np.linspace(0.0, 1.0, 6)
betas = np.linspace(0.1, 0.8, 6)
a_disp = a_disps[task_id]

channel_gamma = 0

fig, ax = plt.subplots()
stats = []
for beta in betas:
    rewards, helstrom = train(
        beta=beta, channel_gamma=channel_gamma, seed=seed, a_disp=a_disp
    )
    stats.append(
        f"a_disp={a_disp:.3f}, beta={beta:.3f}: max reward:{np.max(rewards):.4f} | helstrom bound:{helstrom:.4f}"
    )
    (line,) = ax.plot(rewards, label=f"beta={beta:.3f}", linewidth=0.8)
    ax.axhline(helstrom, linestyle=":", color=line.get_color())

ax.set_title(f"a_disp={a_disp:.3f}")
ax.set_xlabel("epoch")
ax.set_ylabel("reward")
ax.legend()
fig.savefig(
    f"figures/a_disp_{a_disp:.3f}_{time.strftime('%Y-%m-%d_%Hh%M',time.localtime())}.pdf",
    bbox_inches="tight",
)
plt.close(fig)

for s in stats:
    print(s)
