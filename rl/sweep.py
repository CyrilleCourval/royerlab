import matplotlib.pyplot as plt
import numpy as np
import torch

from ppo_gkp import train

seed = int(torch.empty((), dtype=torch.int64).random_().item())

gammas = np.linspace(0.0, 0.1, 6)

stats = []
try:
    for gamma in gammas:
        rewards, helstrom = train(beta=7, channel_gamma=gamma, seed=seed)
        (line,) = plt.plot(rewards, label=f"gamma={gamma:.3f}")
        color = line.get_color()
        plt.axhline(helstrom, linestyle=":", color=color)
        stats.append(
            f"gamma={gamma:.3f}: max reward:{np.max(rewards):.4f} | helstrom bound:{helstrom:.4f}"
        )
except KeyboardInterrupt:
    pass

plt.legend()
plt.savefig("figures/sweep.pdf")
plt.show()
for s in stats:
    print(s)
