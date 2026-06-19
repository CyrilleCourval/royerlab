import matplotlib.pyplot as plt
import numpy as np
import torch
import time
import os

from ppo_gkp import train

seed = int(torch.empty((), dtype=torch.int64).random_().item())


a_disps = np.linspace(0.0, 0.2, 6)
beta = 0.2
channel_gamma = 0.1

os.makedirs("figures", exist_ok=True)

fig, ax = plt.subplots()
stats = []
helstroms = []
for a_disp in a_disps:
    rewards, helstrom = train(
        beta=beta, channel_gamma=channel_gamma, seed=seed, a_disp=a_disp
    )
    stats.append(
        f"a_disp={a_disp:.3f}: max reward:{np.max(rewards):.4f} | helstrom bound:{helstrom:.4f}"
    )
    helstroms.append(helstrom)

    (line,) = ax.plot(rewards, label=f"a_disp={a_disp:.3f}", linewidth=0.8)
    ax.axhline(helstrom, linestyle=":", color=line.get_color())


ax.set_title(f"beta={beta:.3f}")
ax.set_xlabel("epoch")
ax.set_ylabel("reward")
ax.legend()
fig.savefig(
    f"figures/beta_{beta:.3f}_a_disp_sweep_{time.strftime('%Y-%m-%d_%Hh%M',time.localtime())}.pdf",
    bbox_inches="tight",
)
plt.close(fig)


for s in stats:
    print(s)
