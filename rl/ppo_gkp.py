from collections import defaultdict

import os
import json

import matplotlib.pyplot as plt
import torch
from tensordict.nn import TensorDictModule, TensorDictSequential
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn

from torchrl.collectors import SyncDataCollector
from torchrl.envs import (
    Compose,
    TransformedEnv,
    InitTracker,
    BatchSizeTransform,
    Reward2GoTransform,
)
from torch.utils.tensorboard import SummaryWriter
from torchrl.modules import (
    ProbabilisticActor,
    ValueOperator,
    IndependentNormal,
    LSTMModule,
)
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
import multiprocessing
import time
import numpy as np

from gkp_env import GKP_Env


def train(beta, channel_gamma, seed):

    is_fork = multiprocessing.get_start_method() == "fork"
    device = (
        torch.device(0)
        if torch.cuda.is_available() and not is_fork
        else torch.device("cpu")
    )
    base_env = GKP_Env(
        device=device,
        N=40,
        T=20,
        j_max=5,
        beta=beta,
        channel_gamma=channel_gamma,
        channel_l_max=8,
    )

    """
    Define hyperparameters
    """
    num_cells = 256  # number of cells in each layer i.e. output dim.
    lr = 5e-4
    max_grad_norm = 0.1
    critic_coeff = 0.1

    """
    Data collection parameters
    """
    batch = 300
    num_epochs = 1000  # optimization steps per batch of data collected
    total_frames = num_epochs * batch

    """
    PPO parameters
    """
    clip_epsilon = (
        0.1  # clip value for PPO loss: see the equation in the intro for more context.
    )
    gamma = 0.99
    lmbda = 0.95
    entropy_eps = 0.003

    t = Reward2GoTransform(gamma=0.99, out_keys=[("next", "reward_to_go")])
    env = TransformedEnv(
        base_env,
        Compose(
            BatchSizeTransform(batch_size=[batch]),
            InitTracker(),
        ),
    )
    """
    Save parameters
    """
    seed = seed
    # seed = int(torch.empty((), dtype=torch.int64).random_().item())
    run_dir = f"logs/gkp/seed{seed}_{time.strftime('%Y-%m-%d_%Hh%M',time.localtime())}_gamma_{channel_gamma:.3f}_beta_{beta:.1f}"

    os.makedirs(run_dir, exist_ok=True)

    config = {
        "seed": seed,
        "num_cells": num_cells,
        "lr": lr,
        "max_grad_norm": max_grad_norm,
        "critic_coeff": critic_coeff,
        "batch": batch,
        "num_epochs": num_epochs,
        "clip_epsilon": clip_epsilon,
        "gamma": gamma,
        "lmbda": lmbda,
        "entropy_eps": entropy_eps,
        "channel_gamma": base_env.channel_gamma,
        "channel_l_max": base_env.channel_l_max,
        "N": base_env.N,
        "T": base_env.T,
        "j_max": base_env.j_max,
        "beta": base_env.beta,
    }
    # sweep on beta
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    writer = SummaryWriter(run_dir)

    lstm_module = LSTMModule(
        input_size=env.observation_spec["observation"].shape[-1],
        hidden_size=num_cells,
        device=device,
        in_keys=["observation", "recurrent_key_h", "recurrent_key_c"],
        out_keys=["lstm_out", ("next", "recurrent_key_h"), ("next", "recurrent_key_c")],
    )

    actor_net = TensorDictModule(
        nn.Sequential(
            nn.Linear(num_cells, num_cells, device=device),
            nn.ReLU(),
            nn.Linear(num_cells, 2 * env.action_spec.shape[-1], device=device),
            NormalParamExtractor(scale_mapping="biased_softplus_0.1"),
        ),
        in_keys=["lstm_out"],
        out_keys=["loc", "scale"],
    )

    env.append_transform(lstm_module.make_tensordict_primer())

    policy_module = ProbabilisticActor(
        module=TensorDictSequential(lstm_module, actor_net),
        spec=env.action_spec,
        in_keys=["loc", "scale"],
        distribution_class=IndependentNormal,
        return_log_prob=True,
        safe=True,
        # we'll need the log-prob for the numerator of the importance weights
    )
    value_net = nn.Sequential(
        nn.Linear(
            env.observation_spec["observation"].shape[-1], num_cells, device=device
        ),
        nn.ReLU(),
        nn.Linear(num_cells, num_cells, device=device),
        nn.ReLU(),
        nn.Linear(num_cells, 1, device=device),
    )
    value_module = ValueOperator(
        module=value_net,
        in_keys=["observation"],
    )

    collector = SyncDataCollector(
        env,
        policy_module,
        frames_per_batch=batch * base_env.T,
        max_frames_per_traj=base_env.T,
        total_frames=total_frames * base_env.T,
        split_trajs=True,
        reset_at_each_iter=False,
        device=device,
        postproc=t.inv,
    )
    advantage_module = GAE(
        gamma=gamma,
        lmbda=lmbda,
        value_network=value_module,
        average_gae=False,
        device=device,
    )
    loss_module = ClipPPOLoss(
        actor_network=policy_module,
        critic_network=value_module,
        clip_epsilon=clip_epsilon,
        entropy_bonus=True,
        entropy_coeff=entropy_eps,
        # these keys match by default but we set this for completeness
        critic_coeff=critic_coeff,
        loss_critic_type="smooth_l1",
        normalize_advantage=True,
    )

    optim = torch.optim.Adam(loss_module.parameters(), lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, total_frames // batch, 0.0
    )
    logs = defaultdict(list)
    A_t = []
    # iterate over the collector until it reaches the total number of frames it was
    # designed to collect:
    for i, tensordict_data in enumerate(collector):
        # batch_process: compute advantages, save stats
        advantage_module(tensordict_data)
        A_t_epoch = (
            tensordict_data["advantage"].mean(dim=0).cpu().numpy()
        )  # shape [T, 1]
        A_t.append(A_t_epoch)
        adv_mean = tensordict_data["advantage"].mean().item()
        adv_std = tensordict_data["advantage"].std().item()

        td = policy_module(env.reset())

        data_view = tensordict_data.reshape(-1)

        loss_vals = loss_module(data_view.to(device))
        loss_value = (
            loss_vals["loss_objective"]
            + loss_vals["loss_critic"]
            + loss_vals["loss_entropy"]
        )
        loss_value.backward()
        torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_grad_norm)
        optim.step()
        optim.zero_grad()

        # post_steps_log
        train_reward = tensordict_data["next", "reward"][:, -1, 0].float().mean().item()
        print(
            f"iter {i} | reward: {train_reward:.4f} | advantage_mean: {adv_mean:.4f} | advantage_std: {adv_std:.4f} | scale_mean: {td["scale"].mean().item():.4f}"
        )
        lr_val = optim.param_groups[0]["lr"]
        logs["reward"].append(train_reward)
        logs["lr"].append(lr_val)
        writer.add_scalar("reward/train", train_reward, i)
        writer.add_scalar("advantage/mean", adv_mean, i)
        writer.add_scalar("advantage/std", adv_std, i)
        writer.add_scalar("loss/total", loss_value.item(), i)
        writer.add_scalar("loss/objective", loss_vals["loss_objective"].item(), i)
        writer.add_scalar("loss/critic", loss_vals["loss_critic"].item(), i)
        writer.add_scalar("policy/loc_mean", td["loc"].mean().item(), i)
        writer.add_scalar("policy/scale_mean", td["scale"].mean().item(), i)
        writer.add_scalar("train/lr", lr_val, i)
        writer.add_scalar("loss/entropy", loss_vals["loss_entropy"].item(), i)
        # scheduler.step()

    writer.flush()
    writer.close()

    print((torch.trace(base_env.rho_in0).real).item())
    print((torch.trace(base_env.rho_in1).real).item())

    # plt.figure(figsize=(10, 10))
    # plt.plot(logs["reward"], label=f"max={np.max(logs["reward"]):.4f}")
    # plt.axhline(
    #     base_env.helstrom_success.item(),
    #     label=f"helstrom bound={base_env.helstrom_success.item():.4f}",
    #     color="green",
    # )
    # plt.title("rewards (average)")
    # plt.legend()
    # plt.show()

    # A_t_array = np.array(A_t)  # [num_epochs,T]
    # N = 1
    # print(
    #     f"max reward:{np.max(logs["reward"])}:.4f | helstrom bound:{base_env.helstrom_success.item()}:.4f"
    # )

    # A_t_mean = A_t_array[-N:].mean(axis=0)
    # print("A_t_array shape:", A_t_array.shape)
    # print("A_t_mean shape:", A_t_mean.shape)
    # print("A_t_mean:", A_t_mean)
    # plt.plot(range(len(A_t_mean)), A_t_mean)
    # plt.show()

    return np.array(logs["reward"]), base_env.helstrom_success.item()


# train(beta=5, channel_gamma=0.01)
