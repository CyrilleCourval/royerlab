from collections import defaultdict

import matplotlib.pyplot as plt
import torch
from tensordict.nn import TensorDictModule, TensorDictSequential
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn

from torchrl.collectors import SyncDataCollector
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs import (
    Compose,
    DoubleToFloat,
    StepCounter,
    TransformedEnv,
    InitTracker,
)
from torch.utils.tensorboard import SummaryWriter
from torchrl.envs.utils import check_env_specs, ExplorationType, set_exploration_type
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

from pi_pulse_env import env as base_env

"""
Define hyperparameters
"""
is_fork = multiprocessing.get_start_method() == "fork"
device = (
    torch.device(0)
    if torch.cuda.is_available() and not is_fork
    else torch.device("cpu")
)
num_cells = 32  # number of cells in each layer i.e. output dim.
lr = 1e-2
max_grad_norm = 1.0

"""
Data collection parameters
"""
writer = SummaryWriter(
    f"logs/n{base_env.n_target}_{time.strftime('%Y-%m-%d_%Hh%M', time.localtime())}"
)
frames_per_batch = 1000
num_epochs = 50  # optimization steps per batch of data collected
total_frames = num_epochs * frames_per_batch

"""
PPO parameters
"""
sub_batch_size = 500  # cardinality of the sub-samples gathered from the current data in the inner loop
clip_epsilon = (
    0.1  # clip value for PPO loss: see the equation in the intro for more context.
)
gamma = 0.99
lmbda = 0.95
entropy_eps = 0.0

env = TransformedEnv(
    base_env,
    Compose(
        DoubleToFloat(),
        StepCounter(max_steps=5),  # T = 5
        InitTracker(),
    ),
)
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
        NormalParamExtractor(),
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
    nn.Linear(env.observation_spec["observation"].shape[-1], num_cells, device=device),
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
    frames_per_batch=frames_per_batch,
    total_frames=total_frames,
    split_trajs=False,
    device=device,
)
replay_buffer = ReplayBuffer(
    storage=LazyTensorStorage(max_size=frames_per_batch),
    sampler=SamplerWithoutReplacement(),
)
advantage_module = GAE(
    gamma=gamma,
    lmbda=lmbda,
    value_network=value_module,
    average_gae=True,
    device=device,
)

loss_module = ClipPPOLoss(
    actor_network=policy_module,
    critic_network=value_module,
    clip_epsilon=clip_epsilon,
    entropy_bonus=bool(entropy_eps),
    entropy_coeff=entropy_eps,
    # these keys match by default but we set this for completeness
    critic_coeff=2.0,
    loss_critic_type="smooth_l1",
)


optim = torch.optim.Adam(loss_module.parameters(), lr)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optim, total_frames // frames_per_batch, 0.0
)
logs = defaultdict(list)
eval_str = ""

actions_per_epoch = []
policy_params_per_epoch = []
advantage_per_epoch = []
advantage_std_per_epoch = []
fidelity = []
A_t = []
# iterate over the collector until it reaches the total number of frames it was
# designed to collect:
for i, tensordict_data in enumerate(collector):
    # batch_process: compute advantages, save stats
    advantage_module(tensordict_data)
    print("advantage shape:", tensordict_data["advantage"].shape)
    A_t_epoch = (
        tensordict_data["advantage"].mean(dim=0).cpu().numpy()
    )  # shape [T] je pense
    A_t.append(A_t_epoch)
    advantage_per_epoch.append(abs(tensordict_data["advantage"]).mean().item())
    advantage_std_per_epoch.append(tensordict_data["advantage"].std().item())

    # pre_steps_log: save actions and policy params for plotting
    actions_per_epoch.append(tensordict_data["action"].cpu())
    td = policy_module(env.reset())
    policy_params_per_epoch.append((td["loc"].mean().item(), td["scale"].mean().item()))

    # pre_optim_steps: fill replay buffer
    data_view = tensordict_data.reshape(-1)
    replay_buffer.extend(data_view.cpu())

    # optim loop
    for _ in range(frames_per_batch // sub_batch_size):
        # process_optim_batch
        subdata = replay_buffer.sample(sub_batch_size)
        # loss
        loss_vals = loss_module(subdata.to(device))
        loss_value = loss_vals["loss_objective"] + loss_vals["loss_critic"]
        # post_loss: backward + grad clip
        loss_value.backward()
        torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_grad_norm)
        # post_optim
        optim.step()
        optim.zero_grad()

    # post_steps_log
    train_reward = tensordict_data["next", "reward"].float().mean().item()
    print(f"iter {i} | reward: {train_reward:.4f}")
    adv_mean = advantage_per_epoch[-1]
    adv_std = advantage_std_per_epoch[-1]
    lr_val = optim.param_groups[0]["lr"]
    logs["reward"].append(train_reward)
    logs["step_count"].append(tensordict_data["step_count"].max().item())
    logs["lr"].append(lr_val)
    writer.add_scalar("reward/train", train_reward, i)
    writer.add_scalar("advantage/mean", adv_mean, i)
    writer.add_scalar("advantage/std", adv_std, i)
    writer.add_scalar("loss/total", loss_value.item(), i)
    writer.add_scalar("loss/objective", loss_vals["loss_objective"].item(), i)
    writer.add_scalar("loss/critic", loss_vals["loss_critic"].item(), i)
    writer.add_scalar("policy/loc_mean", policy_params_per_epoch[-1][0], i)
    writer.add_scalar("policy/scale_mean", policy_params_per_epoch[-1][1], i)
    writer.add_scalar("train/lr", lr_val, i)
    writer.add_scalar("train/step_count", logs["step_count"][-1], i)
    # pbar.update(tensordict_data.numel())
    cum_reward_str = (
        f"average reward={train_reward: 4.4f} (init={logs['reward'][0]: 4.4f})"
    )
    stepcount_str = f"step count (max): {logs['step_count'][-1]}"
    lr_str = f"lr policy: {lr_val: 4.4f}"
    if i % 10 == 0:
        with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
            eval_rollout = env.rollout(100, policy_module)
            eval_reward = eval_rollout["next", "reward"].mean().item()
            eval_reward_sum = eval_rollout["next", "reward"].sum().item()
            logs["eval reward"].append(eval_reward)
            logs["eval reward (sum)"].append(eval_reward_sum)
            logs["eval step_count"].append(eval_rollout["step_count"].max().item())
            writer.add_scalar("reward/eval", eval_reward, i)
            eval_str = (
                f"eval cumulative reward: {eval_reward_sum: 4.4f} "
                f"(init: {logs['eval reward (sum)'][0]: 4.4f}), "
                f"eval step-count: {logs['eval step_count'][-1]}"
            )
            del eval_rollout
    scheduler.step()
# print("advantage_per_epoch : ", advantage_per_epoch)
# print("advantage_std_per_epoch : ", advantage_std_per_epoch)

writer.flush()
writer.close()

plt.figure(figsize=(10, 10))
plt.plot(logs["reward"])
plt.title("training rewards (average)")
# plt.savefig("results.pdf")
plt.show()

A_t_array = np.array(A_t)  # [num_epochs,T]
N = 10
A_t_mean = A_t_array[-N:].mean(axis=0)
print("A_t_array shape:", A_t_array.shape)
print("A_t_mean shape:", A_t_mean.shape)
print("A_t_mean:", A_t_mean)
plt.plot(range(len(A_t_mean)), A_t_mean)
plt.show()
plt.savefig("A_t_vs_step.pdf")
