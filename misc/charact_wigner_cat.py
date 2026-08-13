from pathlib import Path
import sys
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.env import Env

env = Env(
    N=60,
    T=5,
    j_max=7,
    beta=0.3,
    alpha_cat=2.5,
    encoding="cat",
    channel_gamma=0.0,
    channel_l_max=8,
    a_disp=0.0,
    eps_ancilla=0.0,
)

psi_odd = env.osc_state_reset1  # odd cat
rho_odd = psi_odd[:, None] @ psi_odd[None, :].conj()
psi_even = env.osc_state_reset0  # even cat
rho_even = psi_even[:, None] @ psi_even[None, :].conj()

x = torch.linspace(-10, 10, 201, dtype=torch.float64, device=env.device)
p = torch.linspace(-10, 10, 201, dtype=torch.float64, device=env.device)
chi_odd = torch.zeros(len(p), len(x), dtype=torch.complex128, device=env.device)
chi_even = torch.zeros(len(p), len(x), dtype=torch.complex128, device=env.device)

for i, pi in enumerate(p):
    for j, qj in enumerate(x):
        M1 = torch.exp(1j * 2**0.5 * pi / 2 * env.lambda_x) * env.I_osc
        M2 = torch.exp(-1j * 2**0.5 * qj / 2 * env.lambda_p) * env.I_osc
        D_beta = env.Ux @ M1 @ env.U_dagxUp @ M2 @ env.Up.conj().mT
        chi_odd[i, j] = torch.trace(rho_odd @ D_beta)
        chi_even[i, j] = torch.trace(rho_even @ D_beta)

data = chi_odd.real.cpu().numpy()
max_abs = abs(data).max()

plt.imshow(
    chi_odd.real.cpu().numpy(),
    extent=[x[0].item(), x[-1].item(), p[0].item(), p[-1].item()],
    cmap="bwr",
    origin="lower",
    aspect="equal",
    vmin=-max_abs,
    vmax=max_abs,
)
plt.colorbar(label=r"Re[$\chi$]")
plt.xlabel("q")
plt.ylabel("p")
plt.show()
