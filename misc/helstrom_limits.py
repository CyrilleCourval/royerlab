import matplotlib.pyplot as plt
import numpy as np
from src.gkp_env import GKP_Env

betas = np.linspace(0.005, 2, 101)
gammas = np.linspace(0, 0.9, 101)

helstrom = np.zeros((len(gammas), len(betas)))

for i, gamma in enumerate(gammas):
    for j, beta in enumerate(betas):
        env = GKP_Env(
            N=90,
            T=10,
            j_max=7,
            beta=beta,
            channel_gamma=gamma,
            channel_l_max=8,
        )

        helstrom[i, j] = env.helstrom_success.item()

fig, ax = plt.subplots()
im = ax.imshow(
    helstrom,
    origin="lower",
    aspect="auto",
    extent=[betas[0], betas[-1], gammas[0], gammas[-1]],
)
ax.set_xlabel(r"$\beta$")
ax.set_ylabel(r"$\gamma$")
fig.colorbar(im, ax=ax, label="helstrom bonud")
plt.savefig("figures/helstrom_limits.pdf")
plt.show()
