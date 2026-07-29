import torch
import matplotlib.pyplot as plt
from torch.distributions import Beta

alpha = torch.tensor(2.0)
beta = torch.tensor(2.0)
bg = "#f3eee8"
x = torch.linspace(0, 1, 300)
dist = Beta(alpha, beta)
y = dist.log_prob(x).exp()

plt.figure(figsize=(7, 4), facecolor=bg)
plt.plot(x, y, linewidth=2)

plt.xlabel("action value")
plt.ylabel(r"$\pi_\theta(a)$")
plt.tight_layout()
plt.savefig(f"figures/symmetric_beta_dist.png", dpi=300, facecolor=bg)
