"""PPO training loop for GKP/cat encoding tasks."""

import json
import math
import multiprocessing
import os
import time
from collections import defaultdict

import numpy as np
import torch
from tensordict.nn import TensorDictModule, TensorDictSequential
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchrl.collectors import SyncDataCollector
from torchrl.envs import BatchSizeTransform, Compose, InitTracker, TransformedEnv
from torchrl.modules import (
    ActorValueOperator,
    LSTMModule,
    ProbabilisticActor,
    ValueOperator,
    set_recurrent_mode,
)
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE

from env import Env


def train(beta, alpha_cat, channel_gamma, a_disp, seed, T=5):
    """Train PPO agent on GKP/cat encoding task.

    Args:
        beta: GKP squeezing parameter.
        alpha_cat: Cat state amplitude.
        channel_gamma: Photon loss rate.
        a_disp: Random displacement amplitude.
        seed: Random seed.
        T: Number of feedback rounds.

    Returns:
        Tuple of (reward_trajectory, helstrom_bound)."""

    class ApplyFunc(torch.nn.Module):
        """A module that applies a function on the input during forward."""

        def __init__(self, func, *func_args, **func_kwargs):
            super().__init__()
            self.func = func
            self.func_args = func_args
            self.func_kwargs = func_kwargs

        def forward(self, *x: torch.Tensor) -> torch.Tensor:
            """Apply the module on the input."""
            if len(x) == 1:
                return self.func(x[0], *self.func_args, **self.func_kwargs)

            return self.func(x, *self.func_args, **self.func_kwargs)

    class BetaParamWrapper(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            min_val = 0.2
            x = min_val + torch.nn.functional.softplus(x)
            return torch.chunk(x, 2, -1)

    class Beta(torch.distributions.Beta):
        """
        Reimplementation of the Beta distribution but with
        improved numerical stability for the computation of log_prob.
        """

        threshold = 100

        def log_prob(self, value):
            # Compute the regular log_prob
            concentrations = self._dirichlet.concentration
            x = torch.stack((value, 1 - value), -1)
            beta_log_prob = (
                torch.xlogy(concentrations - 1.0, x).sum(-1)
                + torch.lgamma(concentrations.sum(-1))
                - torch.lgamma(concentrations).sum(-1)
            )
            # Compute the equivalent normal log_prob
            n = concentrations.min(-1)[0]
            r = concentrations.max(-1)[0] / n
            # concentrations = concentrations / n[..., None]
            mu = concentrations[..., 0] / concentrations.sum(-1)
            normal_log_prob = -0.5 * (
                math.log(2 * torch.pi)
                + torch.log(r)
                - 3 * torch.log(1 + r)
                - torch.log(n)
                + (value - mu) ** 2 * ((1 + r) ** 3 / r) * n
            )
            # Choose the normal log_prob when appropriate
            return torch.where(n < self.threshold, beta_log_prob, normal_log_prob)

    is_fork = multiprocessing.get_start_method() == "fork"
    device = (
        torch.device(0)
        if torch.cuda.is_available() and not is_fork
        else torch.device("cpu")
    )
    base_env = Env(
        device=device,
        N=40,
        T=T,
        j_max=6,
        beta=beta,
        alpha_cat=alpha_cat,
        channel_gamma=channel_gamma,
        channel_l_max=8,
        a_disp=a_disp,
        eps_ancilla=0.0,
        encoding="cat",
    )

    # Network and optimizer hyperparameters.
    num_cells = 256
    lr = 5e-5
    max_grad_norm = 1.0
    critic_coeff = 1.0
    """
    Data collection parameters
    """
    batch = 500
    num_epochs = 5000
    total_frames = num_epochs * batch
    num_optim_loops = 7
    num_optim_critic_loops = 2
    clip_epsilon = 0.2
    gamma = 0.99
    lmbda = 0.95
    entropy_eps = 0.005

    # Build the environment with a batch size matching the PPO rollout size.
    env = TransformedEnv(
        base_env,
        Compose(
            BatchSizeTransform(batch_size=[batch]),
            InitTracker(),
        ),
    )
    # Save run metadata and logs under a timestamped directory.
    run_dir = (
        f"logs/cat/{time.strftime('%Y-%m-%d_%Hh%M',time.localtime())}_"
        f"seed{seed}_gamma_{channel_gamma:.3f}_beta_{beta:.3f}_a={base_env.a_disp}"
    )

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
        "alpha_cat": alpha_cat,
        "a_disp": base_env.a_disp,
        "eps_ancilla": base_env.eps_ancilla,
        "num_optim_loops": num_optim_loops,
        "num_optim_critic_loops": num_optim_critic_loops,
        "helstrom_bound": base_env.helstrom_success.item(),
        "encoding": base_env.encoding,
    }
    # sweep on beta
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    writer = SummaryWriter(run_dir)

    # Concatenate the current observation and the previous action for the recurrent policy.
    cat_last = ApplyFunc(torch.cat, dim=-1)
    in_layer = TensorDictModule(
        cat_last, ["observation", "actions_for_rnn"], ["cat_in"]
    )
    # The LSTM summarizes the history before the actor and critic read it.
    lstm_module = LSTMModule(
        input_size=env.observation_spec["observation"].shape[-1]
        + env.action_spec.shape[-1],
        hidden_size=num_cells,
        device=device,
        in_keys=["cat_in", "recurrent_key_h", "recurrent_key_c"],
        out_keys=["hidden", ("next", "recurrent_key_h"), ("next", "recurrent_key_c")],
    )

    env.append_transform(lstm_module.make_tensordict_primer())

    actor_net = TensorDictModule(
        nn.Sequential(
            nn.Linear(num_cells, num_cells, device=device),
            nn.ReLU(),
            nn.Linear(num_cells, num_cells, device=device),
            nn.ReLU(),
            nn.Linear(num_cells, 2 * env.action_spec.shape[-1], device=device),
            BetaParamWrapper(),
        ),
        in_keys=["hidden"],
        out_keys=["concentration1", "concentration0"],
    )
    policy_module = ProbabilisticActor(
        module=actor_net,
        spec=env.action_spec,
        in_keys=["concentration1", "concentration0"],
        distribution_class=lambda concentration1, concentration0: torch.distributions.Independent(
            torch.distributions.Beta(concentration1, concentration0), 1
        ),
        return_log_prob=True,
        safe=True,
    )
    # detach input so critic gradients don't flow into shared LSTM
    value_net = nn.Sequential(
        ApplyFunc(torch.detach),
        nn.Linear(num_cells, num_cells, device=device),
        nn.ReLU(),
        nn.Linear(num_cells, num_cells, device=device),
        nn.ReLU(),
        nn.Linear(num_cells, 1, device=device),
    )
    value_module = ValueOperator(
        module=value_net,
        in_keys=["hidden"],
    )
    common = TensorDictSequential(in_layer, lstm_module)
    actor_value_module = ActorValueOperator(common, policy_module, value_module)
    policy_module = actor_value_module.get_policy_operator()
    value_module = actor_value_module.get_value_operator()

    collector = SyncDataCollector(
        env,
        policy_module,
        frames_per_batch=batch * base_env.T,
        max_frames_per_traj=base_env.T,
        total_frames=total_frames * base_env.T,
        split_trajs=True,
        reset_at_each_iter=True,
        device=device,
        postproc=None,
    )
    advantage_module = GAE(
        gamma=gamma,
        lmbda=lmbda,
        value_network=value_module,
        average_gae=False,
        device=device,
        deactivate_vmap=True,
    )
    advantage_module.set_keys(
        reward="reward",
        done="done",
        terminated="terminated",
    )
    loss_module = ClipPPOLoss(
        actor_network=policy_module,
        critic_network=value_module,
        clip_epsilon=clip_epsilon,
        entropy_bonus=True,
        entropy_coeff=entropy_eps,
        critic_coeff=critic_coeff,
        loss_critic_type="smooth_l1",
        normalize_advantage=True,
        separate_losses=False,
        log_explained_variance=True,
    )

    optim_actor = torch.optim.AdamW(policy_module.parameters(), lr, weight_decay=0.0)
    optim_critic = torch.optim.AdamW(value_module.parameters(), lr, weight_decay=0.0)

    scheduler_actor = torch.optim.lr_scheduler.MultiStepLR(
        optim_actor, milestones=[50, 100, 150], gamma=0.5
    )
    scheduler_critic = torch.optim.lr_scheduler.MultiStepLR(
        optim_critic, milestones=[50, 100, 150], gamma=0.5
    )
    logs = defaultdict(list)
    with set_recurrent_mode(True):
        for i, tensordict_data in enumerate(collector):
            # Run the PPO updates on the collected batch.
            advantage_module(tensordict_data)
            adv_mean = tensordict_data["advantage"].mean().item()
            adv_std = tensordict_data["advantage"].std().item()
            ess = 0.0
            clip_frac = 0.0
            kl_approx = 0.0
            loss_objective_sum = 0.0
            loss_entropy_sum = 0.0
            grad_norm_actor_sum = 0.0

            loss_critic_sum = 0.0
            grad_norm_critic_sum = 0.0
            explained_var_sum = 0.0
            for _ in range(num_optim_loops):
                loss_vals = loss_module(tensordict_data.to(device))
                actor_loss = loss_vals["loss_objective"] + loss_vals["loss_entropy"]
                actor_loss.backward()
                grad_norm_actor = torch.nn.utils.clip_grad_norm_(
                    policy_module.parameters(), max_grad_norm
                )
                optim_actor.step()
                optim_actor.zero_grad()

                ess += loss_vals["ESS"].item()
                clip_frac += loss_vals["clip_fraction"].item()
                kl_approx += loss_vals["kl_approx"].item()

                loss_objective_sum += loss_vals["loss_objective"].item()
                loss_entropy_sum += loss_vals["loss_entropy"].item()
                grad_norm_actor_sum += grad_norm_actor.item()

                explained_var_sum += loss_vals["explained_variance"].mean().item()

                loss_vals = loss_module(tensordict_data.to(device))
                loss_vals["loss_critic"].backward()
                grad_norm_critic = torch.nn.utils.clip_grad_norm_(
                    value_module.parameters(), max_grad_norm
                )
                optim_critic.step()
                optim_critic.zero_grad()

                loss_critic_sum += loss_vals["loss_critic"].item()
                grad_norm_critic_sum += grad_norm_critic.item()

            for _ in range(num_optim_critic_loops):
                loss_vals = loss_module(tensordict_data.to(device))
                loss_vals["loss_critic"].backward()
                grad_norm_critic = torch.nn.utils.clip_grad_norm_(
                    value_module.parameters(), max_grad_norm
                )
                optim_critic.step()
                optim_critic.zero_grad()

                loss_critic_sum += loss_vals["loss_critic"].item()
                grad_norm_critic_sum += grad_norm_critic.item()

            writer.add_scalar("ppo/ess", ess / num_optim_loops, i)
            writer.add_scalar("ppo/clip_fraction", clip_frac / num_optim_loops, i)
            writer.add_scalar("ppo/kl_approx", kl_approx / num_optim_loops, i)
            writer.add_scalar(
                "ppo/explained_variance", explained_var_sum / num_optim_loops, i
            )

            train_reward = (
                tensordict_data["next", "reward"][:, :, 0].sum(1).float().mean().item()
            )
            ancilla_reward = (
                tensordict_data["next", "reward_ancilla"][:, :, 0]
                .sum(1)
                .float()
                .mean()
                .item()
            )
            fid_reward = (
                tensordict_data["next", "reward_fid"][:, :, 0]
                .sum(1)
                .float()
                .mean()
                .item()
            )
            action_std = tensordict_data["action"].std(0).mean(0)
            action_mean = tensordict_data["action"].mean(0).mean(0)
            # sample distribution not action
            print(
                f"iter {i} | reward: {train_reward:.4f} | advantage_mean: {adv_mean:.4f} | "
                f"advantage_std: {adv_std:.4f} | action_std: {action_std} | action_mean: {action_mean}"
            )
            logs["reward"].append(train_reward)
            logs["reward_fid"].append(fid_reward)
            logs["ancilla_reward"].append(ancilla_reward)
            lr_val = optim_actor.param_groups[0]["lr"]
            logs["lr"].append(lr_val)
            a = tensordict_data["concentration1"]
            b = tensordict_data["concentration0"]
            relative_diff = torch.abs(b - a) / (a + b + 1e-12)

            mean = a / (a + b)
            var = a * b / ((a + b) ** 2 * (a + b + 1))
            dist = torch.distributions.Independent(Beta(a, b), 1)
            writer.add_scalar("reward/train", train_reward, i)
            writer.add_scalar("reward_ancilla/train", ancilla_reward, i)
            writer.add_scalar("reward_fid/train", fid_reward, i)
            writer.add_scalar("advantage/mean", adv_mean, i)
            writer.add_scalar("advantage/std", adv_std, i)
            writer.add_scalar("loss/objective", loss_objective_sum / num_optim_loops, i)
            writer.add_scalar(
                "loss/critic",
                loss_critic_sum / (num_optim_critic_loops + num_optim_loops),
                i,
            )
            writer.add_scalar("policy/a_mean", a.mean().item(), i)
            writer.add_scalar("policy/b_mean", b.mean().item(), i)
            writer.add_scalar("policy/mean_mean", mean.mean().item(), i)
            writer.add_scalar("policy/var_mean", var.mean().item(), i)
            writer.add_scalar("policy/entropy_mean", dist.entropy().mean().item(), i)
            writer.add_scalar(
                "policy/relative_diff_mean", relative_diff.mean().item(), i
            )
            writer.add_scalar("policy/relative_diff_max", relative_diff.max().item(), i)
            writer.add_scalar("loss/entropy", loss_entropy_sum / num_optim_loops, i)
            writer.add_scalar(
                "train/grad_norm_actor", grad_norm_actor_sum / num_optim_loops, i
            )
            writer.add_scalar(
                "train/grad_norm_critic",
                grad_norm_critic_sum / (num_optim_critic_loops + num_optim_loops),
                i,
            )
            writer.add_scalar("train/lr", lr_val, i)
            # clip fraction (ppo's defense mechanism)
            # scheduler_actor.step()
            # scheduler_critic.step()

    writer.flush()
    writer.close()

    print((torch.trace(base_env.rho_in[0]).real).item())

    return np.array(logs["reward"]), base_env.helstrom_success.item()
