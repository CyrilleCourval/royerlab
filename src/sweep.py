"""Sweep over hyperparameters and visualize training results for debugging."""

import matplotlib.pyplot as plt
import numpy as np
import torch

from .ppo_gkp import train

seed = int(torch.empty((), dtype=torch.int64).random_().item())

gammas = [0.0]
betas = [0.3]

fig, axes = plt.subplots(2, 2, figsize=(18, 10), sharex=True, sharey=True)
axes = axes.ravel()

stats = []
try:
    for ax, gamma in zip(axes, gammas):
        for beta in betas:
            rewards, helstrom = train(
                beta=beta,
                channel_gamma=gamma,
                seed=seed,
                a_disp=0,
                alpha_cat=1.0,
            )
            (line,) = ax.plot(rewards, label=f"beta={beta:.1f}")
            color = line.get_color()
            ax.axhline(helstrom, linestyle=":", color=color)
            stats.append(
                f"gamma={gamma:.3f}, beta={beta:.1f}: max reward:{np.max(rewards):.4f} | helstrom bound:{helstrom:.4f}"
            )
        ax.set_title(f"gamma={gamma:.3f}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("rewrad")

except KeyboardInterrupt:
    pass

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=len(betas))
# fig.savefig(
#     f"figures/sweep_all_gammas{time.strftime('%Y-%m-%d_%Hh%M',time.localtime())}.pdf",
#     bbox_inches="tight",
# )
plt.show()

for s in stats:
    print(s)
