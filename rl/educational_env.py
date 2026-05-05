import numpy as np
import gymnasium as gym
from gymnasium import spaces, Env


class QubitEnv(Env):
    def __init__(self):
        self.cumulative_reward = 0
        self.done = False

        self.action_space = spaces.Box(low=0.0, high=1.0)  # a in [0,1]
        self.observation_space = spaces.Box(low=0.0, high=1.0)
        self.state = np.array([0.0])  # |g>

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.done = False
        self.state = np.array([0.0])
        return self.state, {}

    def step(self, action):
        a = float(np.clip(action[0], 0.0, 1.0))
        # after applying U(a) : P_e = sin²(pi*a) chance of measuring |e>
        p_e = np.sin(np.pi * a) ** 2
        if self.np_random.random() < p_e:
            m = -1
        else:
            m = 1
        reward = -float(m)
        self.state = np.array([1.0])
        terminated = True
        truncated = False
        info = {}
        return self.state, reward, terminated, truncated, info


gym.register(
    id="QubitEnv-v0",
    entry_point="educational_env:QubitEnv",
)
