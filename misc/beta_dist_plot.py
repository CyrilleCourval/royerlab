from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.distributions import Beta

style_path = Path(
    r"C:\Users\sircy\Downloads\BEC-group-template-main\BEC-group-template-main\Python plots\Matplotlib style\BEC_pres_ppt.mplstyle"
)
plt.style.use(style_path)

alpha = torch.tensor(2.0)
beta = torch.tensor(2.0)

x = torch.linspace(0, 1, 300)
dist = Beta(alpha, beta)
y = dist.log_prob(x).exp()

plt.plot(x, y, linewidth=2)
plt.xlabel("action value")
plt.ylabel(r"$\pi_\theta(a)$")
plt.tight_layout()
plt.savefig("figures/symmetric_beta_dist.png")
