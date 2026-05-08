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
)
from torchrl.envs.transforms.transforms import _apply_to_composite
from torchrl.envs.utils import check_env_specs, step_mdp


class PiPulseEnv(EnvBase):
    def __init__(self, td_params=None, seed=None, device="cpu"):
        if td_params is None:
            td_params = self.gen_params()
        super().__init__(device=device, batch_size=[])
        self._make_spec(td_params)
        self._td_params = td_params
        if seed is None:
            seed = torch.empty((), dtype=torch.int64).random_().item()
        self.set_seed(seed)

    def gen_params(n_target=3, batch_size=None) -> TensorDictBase:
        if batch_size is None:
            batch_size = []

    def _make_spec(self, td_params):
        T = int(td_params["params", "T"].item())
        self.observation_spec = Composite(
            observation=Unbounded(shape=(T,), dtype=torch.float32),
        )
        Phi = int(td_params["params", "Phi"].item())
        self.action_spec = Composite(
            phi=Unbounded(shape=(Phi,), dtype=torch.float32),
        )
        self.state_spec = self.observation_spec.clone()
        self.reward_spec = Unbounded(shape=(1,), dtype=torch.float32)

    def _reset(self, tensordict):
        if tensordict is not None and "params" in tensordict.keys():
            params = tensordict["params"]
        else:
            params = self._td_params.clone()

        N = int(params["N"].item())
        T = int(params["T"].item())

        psi = torch.zeros(N, dtype=torch.complex64, device=self.device)
        psi[0] = 1.0 + 0.0j  # |0>

        params = params.clone()
        params["step"] = torch.tensor(0, dtype=torch.int32, device=self.device)
        obs = torch.zeros(T, dtype=torch.float32, device=self.device)
        obs[0] = 1.0

        return TensorDict(
            {
                "observation": obs,
                "psi": psi,
                "params": params,
            },
            batch_size=self.batch_size,
            device=self.device,
        )

    def _step(self, tensordict):
        a = tensordict["params", "a"]
        a_dag = tensordict["params", "a_dag"]
        psi = tensordict["psi"]  # current state
        phi = tensordict["action", "phi"]  # shape (N,)
        alpha_re = tensordict["action", "alpha_re"]
        alpha_im = tensordict["action", "alpha_im"]
        alpha = torch.complex(alpha_re, alpha_im)
        T = tensordict["params", "T"]
        n_target = tensordict["params", "n_target"]

        # ctrl circuit
        D = torch.linalg.matrix_exp(alpha * a_dag - alpha.conj() * a)
        psi = D @ psi
        psi = torch.exp(1j * phi) * psi
        psi = D.conj().T @ psi
        psi = psi / torch.linalg.norm(psi)

        step = tensordict["params", "step"] + 1
        done = step == tensordict["params", "T"]

        T_int = int(tensordict["params", "T"].item())
        obs = torch.zeros(T_int, dtype=torch.float32, device=self.device)
        if not done:
            obs[int(step.item())] = 1.0

        # reward circuit
        F = torch.abs(psi[n_target]) ** 2
        u = torch.rand(F.shape, generator=self.rng).to(F.device)
        m2 = 1.0 - 2.0 * (u < F).float()  # u < F -> m2 = -1, sinon m2 = +1
        reward = (-m2).unsqueeze(-1)

        params = tensordict["params"].clone()
        params["step"] = step
        out = TensorDict(
            {
                "observation": obs,
                "psi": psi,
                "params": params,
                "reward": reward,
                "done": done,
                "terminated": done,
            },
            tensordict.shape,
        )
        return out
