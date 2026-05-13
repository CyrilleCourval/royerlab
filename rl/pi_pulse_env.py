from typing import Optional

import torch
from tensordict import TensorDict, TensorDictBase

from torchrl.data import Composite, Unbounded
from torchrl.envs import (
    EnvBase,
)
from torchrl.envs.transforms.transforms import _apply_to_composite
from torchrl.envs.utils import check_env_specs, step_mdp
import multiprocessing


# BatchSizeTransform
class PiPulseEnv(EnvBase):
    def __init__(self, seed=None, device="cpu", n_target=1):
        super().__init__(device=device, batch_size=[])
        self.gen_params(n_target)
        self._make_spec()
        if seed is None:
            seed = torch.empty((), dtype=torch.int64).random_().item()
        self.set_seed(seed)

    def gen_params(self, n_target) -> TensorDictBase:
        self.N = 20
        self.Phi = 15
        self.n_target = n_target
        self.T = 5
        self.a = torch.zeros(
            (self.N, self.N), dtype=torch.complex64, device=self.device
        )
        idx = torch.arange(self.N - 1, device=self.device)
        self.a[idx, idx + 1] = torch.sqrt(torch.arange(1, self.N).float()).to(
            dtype=torch.complex64, device=self.device
        )
        self.psi_reset = torch.zeros(self.N, dtype=torch.complex64, device=self.device)[
            :, None
        ]
        self.psi_reset[0] = 1.0 + 0.0j  # |0>

        x = (self.a + self.a.conj().T) / 2**0.5
        p = 1j * (self.a.conj().T - self.a) / 2**0.5
        self.lambda_x, self.Ux = torch.linalg.eigh(x)
        self.lambda_p, self.Up = torch.linalg.eigh(p)
        self.U_dagxUp = self.Ux.conj().T @ self.Up

    def _make_spec(self):
        self.observation_spec = Composite(
            observation=Unbounded(shape=(self.T,), dtype=torch.float32),
        )
        self.action_spec = Unbounded(shape=(self.Phi + 2,), dtype=torch.float32)
        self.reward_spec = Unbounded(shape=(1,), dtype=torch.float32)

    def _reset(self, tensordict):
        batch = tensordict.batch_size if tensordict is not None else self.batch_size
        self.psi = self.psi_reset.expand(*batch, self.N, 1).clone()

        obs = torch.zeros(*batch, self.T, dtype=torch.float32, device=self.device)
        # obs[..., 0] = 1.0

        return TensorDict(
            observation=obs,
            batch_size=(
                tensordict.batch_size if tensordict is not None else self.batch_size
            ),
            device=self.device,
        )

    def _step(self, tensordict):
        action = tensordict["action"]  # shape (Phi+2,)
        phi = action[..., : self.Phi]
        alpha_re = action[..., self.Phi : self.Phi + 1]
        alpha_im = action[..., self.Phi + 1 : self.Phi + 2]

        # ctrl circuit
        D = (
            self.Ux
            * torch.exp(1j * 2**0.5 * alpha_im * self.lambda_x)
            @ self.U_dagxUp
            * torch.exp(-1j * 2**0.5 * alpha_re * self.lambda_p)
            @ self.Up.conj().T
            * torch.exp(-1j * alpha_im * alpha_re)
        )
        snap = torch.ones(self.N, dtype=torch.complex64, device=self.device)
        snap[: self.Phi] = torch.exp(1j * phi)
        self.psi = D.conj().T @ (snap[:, None] * (D @ self.psi))

        # reward circuit
        F = torch.abs(self.psi[self.n_target, 0]) ** 2
        u = torch.rand(1, generator=self.rng).to(self.device)
        m2 = torch.ones(1, device=self.device)
        m2[u < F] = -1.0
        reward = -m2

        done = torch.zeros(
            (*tensordict.batch_size, 1), dtype=torch.bool, device=self.device
        )

        obs = torch.zeros(self.T, dtype=torch.float32, device=self.device)
        # obs[0] = F
        out = TensorDict(
            {
                "observation": obs,
                "reward": reward,
                "done": done,
            },
            tensordict.shape,
        )
        return out

    def _set_seed(self, seed: Optional[int]) -> None:
        rng = torch.manual_seed(seed)
        self.rng = rng


is_fork = multiprocessing.get_start_method() == "fork"
device = (
    torch.device(0)
    if torch.cuda.is_available() and not is_fork
    else torch.device("cpu")
)
env = PiPulseEnv(device=device)
check_env_specs(env)
