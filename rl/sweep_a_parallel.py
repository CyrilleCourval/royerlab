import matplotlib.pyplot as plt
import numpy as np
import torch
import time
import os

from ppo_gkp import train

seed = int(torch.empty((), dtype=torch.int64).random_().item())


a_disps = np.linspace(0.0, 0.2, 6)
task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
a_disp = a_disps[task_id]
beta = 0.3
channel_gamma = 0.1

rewards, helstrom = train(
    beta=beta,
    channel_gamma=channel_gamma,
    seed=seed,
    a_disp=a_disp,
)
