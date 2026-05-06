import torch
from tensordict import TensorDict

from torchrl.data import Bounded, Composite, Unbounded
from torchrl.envs import (
    EnvBase,
)
from torchrl.envs.transforms.transforms import _apply_to_composite
from torchrl.envs.utils import check_env_specs, step_mdp


class QubitEnv(EnvBase):
    def __init__(self, seed=None, device="cpu"):
        super().__init__(device=device, batch_size=[])
        self._make_spec()
        if seed is None:
            seed = torch.empty((), dtype=torch.int64).random_().item()
        self.set_seed(seed)

    def _make_spec(self):
        self.observation_spec = Composite(
            observation=Bounded(
                low=torch.zeros(1), high=torch.ones(1), shape=(1,), dtype=torch.float32
            ),
        )
        self.state_spec = self.observation_spec.clone()
        self.action_spec = Bounded(
            low=torch.zeros(1),
            high=torch.ones(1),
            shape=(1,),
            dtype=torch.float32,
        )
        self.reward_spec = Unbounded(shape=(1,), dtype=torch.float32)

    def _reset(self, tensordict):
        observation = torch.zeros(1, dtype=torch.float32, device=self.device)
        return TensorDict(
            {"observation": observation},
            batch_size=[],
            device=self.device,
        )

    def _step(self, tensordict):
        a = (
            tensordict["action"].squeeze(-1).clamp(0.0, 1.0)
        )  # squeeze to get a scalar, clamp because we are only interested in the interval [0,1]
        # after applying U(a) : P_e = sin²(pi*a) chance of measuring |e>
        p_e = torch.sin(torch.pi * a) ** 2
        u = torch.rand(p_e.shape, generator=self.rng).to(p_e.device)
        m = 1.0 - 2.0 * (u < p_e).float()  # |e> -> m=-1, |g> -> m=+1
        reward = (-m).unsqueeze(-1)  # R = -m, unsqueeze : shape () -> shape (1,)
        terminated = torch.ones(1, dtype=torch.bool, device=self.device)
        obs = (u < p_e).float().unsqueeze(-1)  # 1 if |e>, 0 if |g>
        return TensorDict(
            {
                "observation": obs,
                "reward": reward,
                "terminated": terminated,
                "done": terminated,
            },
            batch_size=[],
            device=self.device,
        )

    def _set_seed(self, seed: int | None) -> None:
        rng = torch.Generator()
        if seed is not None:
            rng.manual_seed(seed)
        self.rng = rng


"""env = QubitEnv()
check_env_specs(env)
print("observation_spec:", env.observation_spec)
print("state_spec:", env.state_spec)
print("reward_spec:", env.reward_spec)
td = env.reset()
print("reset tensordict", td)

td = env.rand_step(td)
print("random step tensordict", td)"""
