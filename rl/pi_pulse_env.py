from collections import defaultdict
from typing import Optional

import numpy as np
import torch
import tqdm
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import TensorDictModule
from torch import nn

from torchrl.data import Bounded, Composite, Unbounded
from torchrl.envs import (
    CatTensors,
    EnvBase,
    Transform,
    TransformedEnv,
    UnsqueezeTransform,
    StepCounter,
)
from torchrl.envs.transforms.transforms import _apply_to_composite
from torchrl.envs.utils import check_env_specs, step_mdp


# BatchSizeTransform
class PiPulseEnv(EnvBase):
    def __init__(self, seed=None, device="cpu"):
        self.gen_params(4)
        super().__init__(device=device, batch_size=[])
        self._make_spec()
        if seed is None:
            seed = torch.empty((), dtype=torch.int64).random_().item()
        self.set_seed(seed)

    def gen_params(self, n_target) -> TensorDictBase:
        N = 20
        self.Phi = 15
        self.n_target = n_target
        self.T = 5
        self.a = torch.zeros((N, N), dtype=torch.complex64)
        self.psi_reset = torch.zeros(self.N, dtype=torch.complex64, device=self.device)[
            :, None
        ]
        self.psi_reset[0] = 1.0 + 0.0j  # |0>

    def _make_spec(self):
        self.observation_spec = Composite(
            observation=Unbounded(shape=(self.T,), dtype=torch.float32),
        )
        self.action_spec = Composite(
            phi=Unbounded(shape=(self.Phi,), dtype=torch.float32),
            alpha_re=Unbounded(shape=(1,), dtype=torch.float32),
            alpha_im=Unbounded(shape=(1,), dtype=torch.float32),
        )
        self.reward_spec = Unbounded(shape=(1,), dtype=torch.float32)

    def _reset(self, tensordict):
        self.psi = self.psi_reset

        obs = torch.ones(1, dtype=torch.float32, device=self.device)

        return TensorDict(
            observation=obs,
            batch_size=(
                tensordict.batch_size if tensordict is not None else self.batch_size
            ),
            device=self.device,
        )

    def _step(self, tensordict):
        a_dag = self.a.conj().T
        self.psi = tensordict["psi"]  # current state
        phi = tensordict["action", "Phi"]  # shape (T,)
        alpha_re = tensordict["action", "alpha_re"]
        alpha_im = tensordict["action", "alpha_im"]
        alpha = torch.complex(alpha_re, alpha_im)[:, None, None]

        # ctrl circuit
        D = torch.linalg.matrix_exp(
            alpha * a_dag - alpha.conj() * self.a
        )  # a diagonaliser
        self.psi = D.conj().T @ (torch.exp(1j * phi) * (D @ self.psi))
        # psi = psi / torch.linalg.norm(psi)

        # StepCounter
        done = torch.zeros_like(F, dtype=bool)

        obs = torch.zeros(self.T, dtype=torch.float32, device=self.device)

        # reward circuit
        F = torch.abs(self.psi[self.n_target]) ** 2
        u = torch.rand(F.shape, generator=self.rng).to(F.device)
        m2 = torch.ones_like(F)
        m2[u < F] *= -1
        reward = -m2.unsqueeze(-1)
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
