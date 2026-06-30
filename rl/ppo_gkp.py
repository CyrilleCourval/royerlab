from collections import defaultdict

import os
import json

import matplotlib.pyplot as plt
import torch
from tensordict.nn import TensorDictModule, TensorDictSequential
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn
from torchrl.modules import set_recurrent_mode, IndependentNormal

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
    LSTMModule,
    ActorValueOperator,
)
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
import multiprocessing
import time
import numpy as np

from gkp_env import GKP_Env


def train(beta, channel_gamma, a_disp, seed):
    class TanhNormal(torch.distributions.TransformedDistribution):
        base_dist: IndependentNormal
        arg_constraints = {"scale": torch.distributions.constraints.positive}
        has_rsample = True

        def __init__(self, *args, **kwargs):
            base_dist = IndependentNormal(*args, **kwargs)
            super().__init__(
                base_dist, [torch.distributions.transforms.TanhTransform()]
            )

        @property
        def mode(self):
            return torch.tanh(self.base_dist.mean)

        @property
        def deterministic_sample(self):
            return self.mode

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
            else:
                return self.func(x, *self.func_args, **self.func_kwargs)

    is_fork = multiprocessing.get_start_method() == "fork"
    device = (
        torch.device(0)
        if torch.cuda.is_available() and not is_fork
        else torch.device("cpu")
    )
    base_env = GKP_Env(
        device=device,
        N=60,
        T=10,
        j_max=5,
        beta=beta,
        channel_gamma=channel_gamma,
        channel_l_max=8,
        a_disp=a_disp,
        eps_ancilla=0,
    )

    """
    Define hyperparameters
    """
    num_cells = 256  # number of cells in each layer i.e. output dim.
    lr = 1e-3
    max_grad_norm = 1.0
    critic_coeff = 0.1

    """
    Data collection parameters
    """
    batch = 50
    num_epochs = 800
    total_frames = num_epochs * batch

    """
    PPO parameters
    """
    clip_epsilon = (
        0.2  # clip value for PPO loss: see the equation in the intro for more context.
    )
    gamma = 0.99
    lmbda = 0.95
    entropy_eps = 1e-4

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
    run_dir = f"logs/gkp_new/seed{seed}_{time.strftime('%Y-%m-%d_%Hh%M',time.localtime())}_gamma_{channel_gamma:.3f}_beta_{beta:.3f}_a={base_env.a_disp}"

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
        "a_disp": base_env.a_disp,
        "eps_ancilla": base_env.eps_ancilla,
    }
    # sweep on beta
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    writer = SummaryWriter(run_dir)
    cat_last = ApplyFunc(torch.cat, dim=-1)
    in_layer = TensorDictModule(
        cat_last, ["observation", "actions_for_rnn"], ["cat_in"]
    )
    # input = observation + previous action + hidden state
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
            nn.Linear(num_cells, 2 * env.action_spec.shape[-1], device=device),
            NormalParamExtractor(scale_mapping="biased_softplus_0.5"),
        ),
        in_keys=["hidden"],
        out_keys=["loc", "scale"],
    )

    policy_module = ProbabilisticActor(
        module=actor_net,
        spec=env.action_spec,
        in_keys=["loc", "scale"],
        distribution_class=IndependentNormal,
        return_log_prob=True,
        safe=True,
        # we'll need the log-prob for the numerator of the importance weights
    )
    # maybe detach value net
    value_net = nn.Sequential(
        ApplyFunc(torch.detach),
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
    # advantage_module.set_keys(reward="reward_to_go")
    loss_module = ClipPPOLoss(
        actor_network=policy_module,
        critic_network=value_module,
        clip_epsilon=clip_epsilon,
        entropy_bonus=True,
        entropy_coeff=entropy_eps,
        # these keys match by default but we set this for completeness
        critic_coeff=5 * critic_coeff,
        loss_critic_type="smooth_l1",
        normalize_advantage=True,
    )

    optim = torch.optim.Adam(loss_module.parameters(), lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, total_frames // batch, 0.0
    )
    logs = defaultdict(list)
    # iterate over the collector until it reaches the total number of frames it was
    # designed to collect:
    with set_recurrent_mode(True):
        for i, tensordict_data in enumerate(collector):
            td = policy_module(env.reset())
            advantage_module(tensordict_data)
            adv_mean = tensordict_data["advantage"].mean().item()
            adv_std = tensordict_data["advantage"].std().item()
            for j in range(3):
                optim.zero_grad()
                loss_vals = loss_module(tensordict_data.to(device))
                loss_value = (
                    loss_vals["loss_objective"]
                    + loss_vals["loss_critic"]
                    + loss_vals["loss_entropy"]
                )
                loss_value.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    loss_module.parameters(), max_grad_norm
                )
                optim.step()
                if j == 0:
                    writer.add_scalar("train/grad_norm", grad_norm, i)
                    writer.add_scalar("ppo/ess", loss_vals["ESS"].item(), i)

            # post_steps_log
            train_reward = (
                tensordict_data["next", "reward"][:, -1, 0].float().mean().item()
            )
            action_std = tensordict_data["action"].std(0).mean(0)
            print(
                f"iter {i} | reward: {train_reward:.4f} | advantage_mean: {adv_mean:.4f} | advantage_std: {adv_std:.4f} | scale_mean: {td["scale"].mean().item():.4f} | action_std: {action_std}"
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
            writer.add_scalar("loss/entropy", loss_vals["loss_entropy"].item(), i)
            scheduler.step()

    writer.flush()
    writer.close()

    print((torch.trace(base_env.rho_in0).real).item())
    print((torch.trace(base_env.rho_in1).real).item())

    return np.array(logs["reward"]), base_env.helstrom_success.item()
