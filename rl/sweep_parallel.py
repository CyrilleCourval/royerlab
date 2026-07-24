import sys
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import time

from ppo_gkp import train

task_id = int(sys.argv[1])  # get the value of the $SLURM_ARRAY_TASK_ID

seed = int(torch.empty((), dtype=torch.int64).random_().item())

Ts = [2, 3, 4, 5, 6, 8]  # feedback rounds, matches T in GKP_Env
betas = np.linspace(0.1, 0.8, 6)
gamma = 0.0
a_disp = 0.0

T = Ts[task_id]

os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots()
stats = []
for beta in betas:
    rewards, helstrom = train(
        beta=beta, T=T, channel_gamma=gamma, seed=seed, a_disp=a_disp
    )
    stats.append(
        f"T={T}, beta={beta:.3f}: max reward:{np.max(rewards):.4f} | helstrom bound:{helstrom:.4f}"
    )
    (line,) = ax.plot(rewards, label=f"beta={beta:.3f}", linewidth=0.8)
    ax.axhline(helstrom, linestyle=":", color=line.get_color())

ax.set_title(f"T={T}")
ax.set_xlabel("epoch")
ax.set_ylabel("reward")
ax.legend()
fig.savefig(
    f"figures/{time.strftime('%Y-%m-%d_%Hh%M', time.localtime())}_T_{T}.pdf",
    bbox_inches="tight",
)
plt.close(fig)

for s in stats:
    print(s)
