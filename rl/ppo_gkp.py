from collections import defaultdict

import os
import json

import torch
from tensordict.nn import TensorDictModule, TensorDictSequential
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn
from torchrl.modules import set_recurrent_mode, IndependentNormal

from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.collectors import SyncDataCollector
from torchrl.envs import (
    Compose,
    TransformedEnv,
    InitTracker,
    BatchSizeTransform,
    TensorDictPrimer,
)
from torchrl.data import Unbounded
from torch.utils.tensorboard import SummaryWriter
from torchrl.modules import (
    ProbabilisticActor,
    ValueOperator,
    ActorValueOperator,
    LSTMModule,
)
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
import multiprocessing
import time
import numpy as np

from gkp_env import GKP_Env
from dvrl import DVRL, DVRLLoss


def train(beta, channel_gamma, a_disp, seed):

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
        T=3,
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
    num_cells = 512  # number of cells in each layer i.e. output dim.
    lr = 1e-5
    max_grad_norm = 0.1
    critic_coeff = 0.5
    """
    DVRL parameters
    """
    K = 50
    latent_dim = 4
    history_dim = 10
    dvrl_coeff = 0.5
    """
    Data collection parameters
    """
    batch = 100
    num_epochs = 10000
    total_frames = num_epochs * batch
    num_optim_loops = 5
    """
    PPO parameters
    """
    clip_epsilon = (
        0.1  # clip value for PPO loss: see the equation in the intro for more context.
    )
    gamma = 0.99
    lmbda = 0.95
    entropy_eps = 0.0001

    # primer = TensorDictPrimer(
    #     primers={
    #         "particles": Unbounded(
    #             shape=(K, 1 + history_dim), dtype=torch.float32, device=device
    #         ),
    #     },
    #     default_value=0.0,
    #     expand_specs=True,
    # )
    env = TransformedEnv(
        base_env,
        Compose(
            BatchSizeTransform(batch_size=[batch]),
            InitTracker(),
            # primer,
        ),
    )
    """
    Save parameters
    """
    seed = seed
    # seed = int(torch.empty((), dtype=torch.int64).random_().item())
    run_dir = f"logs/gkp_fidelity/seed{seed}_{time.strftime('%Y-%m-%d_%Hh%M',time.localtime())}_gamma_{channel_gamma:.3f}_beta_{beta:.3f}_a={base_env.a_disp}"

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
        "num_particles": K,
        "latent_dim": latent_dim,
        "history_dim": history_dim,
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

    dvrl = DVRL(
        K=K,
        obs_dim=env.observation_spec["observation"].shape[-1],
        act_dim=env.action_spec.shape[-1],
        latent_dim=latent_dim,
        history_dim=history_dim,
        ess_resample=0.5,
        device_RNN=device,
    ).to(device)
    dvrl_module = TensorDictModule(
        dvrl,
        in_keys=["observation", "actions_for_rnn", "particles"],
        out_keys=["belief", ("next", "particles")],
    )
    concat_features = TensorDictModule(
        ApplyFunc(torch.cat, dim=-1),
        in_keys=["belief", "hidden"],
        out_keys=["features"],
    )

    feature_dim = history_dim + num_cells
    # maybe 2 actors 1 pour déterminer quel état logique l'autre pour déterminer actions
    actor_net = TensorDictModule(
        nn.Sequential(
            nn.Linear(num_cells, num_cells, device=device),
            nn.ReLU(),
            nn.Linear(num_cells, num_cells, device=device),
            nn.ReLU(),
            nn.Linear(num_cells, 2 * env.action_spec.shape[-1], device=device),
            NormalParamExtractor(scale_mapping="biased_softplus_1.0"),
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
    replay_buffer = ReplayBuffer(
        storage=LazyTensorStorage(max_size=batch * base_env.T),
        sampler=SamplerWithoutReplacement(),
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
        # these keys match by default but we set this for completeness
        critic_coeff=critic_coeff,
        loss_critic_type="smooth_l1",
        normalize_advantage=True,
    )
    dvrl_loss_module = DVRLLoss()

    actor_params = (
        list(policy_module.parameters())
        # + list(common.parameters())
        # + list(dvrl_loss_module.parameters())
    )
    critic_params = list(value_module.parameters())
    optim = torch.optim.AdamW(loss_module.parameters(), lr)
    optim_actor = torch.optim.AdamW(actor_params, lr)
    optim_critic = torch.optim.AdamW(critic_params, lr)
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    #     optim, total_frames // batch, 0.0
    # )
    logs = defaultdict(list)
    # iterate over the collector until it reaches the total number of frames it was
    # designed to collect:
    with set_recurrent_mode(True):
        for i, tensordict_data in enumerate(collector):
            td = policy_module(env.reset().to(device))

            # data_view_full = tensordict_data.reshape(-1)
            # replay_buffer.extend(data_view_full.cpu())

            # belief_out = common(data_view_full)
            # fixed_belief_flat = belief_out["belief"]  # grad ->common
            # fixed_particles_next_flat = belief_out[("next", "particles")]

            # fixed_belief = fixed_belief_flat.reshape(*tensordict_data.batch_size, -1)
            # next_belief = torch.zeros_like(fixed_belief)
            # next_belief[:, :-1] = fixed_belief[:, 1:]
            # next_belief[:, -1] = fixed_belief[:, -1]

            # tensordict_data["belief"] = fixed_belief
            # tensordict_data["next", "belief"] = next_belief

            advantage_module(tensordict_data)
            adv_mean = tensordict_data["advantage"].mean().item()
            adv_std = tensordict_data["advantage"].std().item()

            # data_view_dvrl = tensordict_data.reshape(-1)
            # data_view_dvrl["particles"] = fixed_particles_next_flat
            # loss_dvrl = dvrl_loss_module(data_view_dvrl.to(device))
            # data_view["belief"] = fixed_belief_flat
            loss_vals = loss_module(tensordict_data.to(device))

            # actor_loss = (
            #     loss_vals["loss_objective"]
            #     + loss_vals["loss_entropy"]
            #     # + dvrl_coeff * loss_dvrl["loss_DVRL"]
            # )
            # actor_loss.backward()
            # grad_norm_actor = torch.nn.utils.clip_grad_norm_(
            #     actor_params, max_grad_norm
            # )
            # optim_actor.step()
            # optim_actor.zero_grad()
            # optim_critic.zero_grad()

            # writer.add_scalar("train/grad_norm_actor", grad_norm_actor, i)
            writer.add_scalar("ppo/ess", loss_vals["ESS"].item(), i)

            # detached_belief_flat = fixed_belief_flat.detach()
            for j in range(num_optim_loops):
                # data_view = tensordict_data.reshape(-1)
                # data_view["belief"] = detached_belief_flat
                loss_vals = loss_module(tensordict_data.to(device))
                loss_value = (
                    loss_vals["loss_objective"]
                    + loss_vals["loss_critic"]
                    + loss_vals["loss_entropy"]
                )
                loss_value.backward()
                torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_grad_norm)
                optim.step()
                optim.zero_grad()
                # if j == 0:
                #     writer.add_scalar("train/grad_norm_critic", grad_norm_critic, i)

            # post_steps_log
            train_reward = (
                tensordict_data["next", "reward"][:, -1, 0].float().mean().item()
            )
            action_std = tensordict_data["action"].std(0).mean(0)
            print(
                f"iter {i} | reward: {train_reward:.4f} | advantage_mean: {adv_mean:.4f} | advantage_std: {adv_std:.4f} | scale_mean: {td["scale"].mean().item():.4f} | action_std: {action_std}"
            )
            logs["reward"].append(train_reward)
            writer.add_scalar("reward/train", train_reward, i)
            writer.add_scalar("advantage/mean", adv_mean, i)
            writer.add_scalar("advantage/std", adv_std, i)
            # total_loss_last = actor_loss.item() + critic_loss.item()
            # writer.add_scalar("loss/total", total_loss_last, i)
            writer.add_scalar("loss/objective", loss_vals["loss_objective"].item(), i)
            writer.add_scalar("loss/critic", loss_vals["loss_critic"].item(), i)
            # writer.add_scalar("loss/dvrl", loss_dvrl["loss_DVRL"].item(), i)
            writer.add_scalar("policy/loc_mean", td["loc"].mean().item(), i)
            writer.add_scalar("policy/scale_mean", td["scale"].mean().item(), i)
            writer.add_scalar("loss/entropy", loss_vals["loss_entropy"].item(), i)
            # scheduler.step()

    writer.flush()
    writer.close()

    print((torch.trace(base_env.rho_in0).real).item())

    return np.array(logs["reward"]), base_env.helstrom_success.item()
