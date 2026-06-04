import matplotlib.pyplot as plt
import numpy as np
import torch

from ppo_gkp import train

seed = int(torch.empty((), dtype=torch.int64).random_().item())

gammas = np.linspace(0.0, 0.1, 6)
betas = np.linspace(1, 6, 6)

stats = []
try:
    for beta in betas:
        plt.figure(figsize=(10, 6))
        for gamma in gammas:
            rewards, helstrom = train(beta=beta, channel_gamma=gamma, seed=seed)
            (line,) = plt.plot(rewards, label=f"gamma={gamma:.3f}")
            color = line.get_color()
            plt.axhline(helstrom, linestyle=":", color=color)
            stats.append(
                f"gamma={gamma:.3f}, beta={beta:.1f}: max reward:{np.max(rewards):.4f} | helstrom bound:{helstrom:.4f}"
            )
        plt.title(f"Reward vs epoch | beta={beta:.1f}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"figures/sweep_beta_{beta:.1f}.pdf")
        plt.show()

except KeyboardInterrupt:
    pass

for s in stats:
    print(s)
