import multiprocessing
from collections import defaultdict

import matplotlib.pyplot as plt
import torch
from educational_env import QubitEnv
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn
from torchrl.collectors import SyncDataCollector
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs import Compose, DoubleToFloat, StepCounter, TransformedEnv
from torchrl.envs.utils import (ExplorationType, check_env_specs,
                                set_exploration_type)
from torchrl.modules import (IndependentNormal, ProbabilisticActor,
                             ValueOperator)
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
from tqdm import tqdm

"""
Define hyperparameters
"""
is_fork = multiprocessing.get_start_method() == "fork"
device = (
    torch.device(0)
    if torch.cuda.is_available() and not is_fork
    else torch.device("cpu")
)
num_cells = 10  # number of cells in each layer i.e. output dim.
lr = 3e-2
max_grad_norm = 1.0

"""
Data collection parameters
"""
frames_per_batch = 30
num_epochs = 50  # optimization steps per batch of data collected
total_frames = num_epochs * frames_per_batch

"""
PPO parameters
"""
sub_batch_size = frames_per_batch  # cardinality of the sub-samples gathered from the current data in the inner loop
clip_epsilon = (
    0.1  # clip value for PPO loss: see the equation in the intro for more context.
)
gamma = 0.99
lmbda = 0.95
entropy_eps = 0


base_env = QubitEnv(device=device)

env = TransformedEnv(
    base_env,
    Compose(
        DoubleToFloat(),
        StepCounter(),
    ),
)

actor_net = nn.Sequential(
    nn.Linear(env.observation_spec["observation"].shape[-1], num_cells, device=device),
    nn.ReLU(),
    nn.Linear(num_cells, 2 * env.action_spec.shape[-1], device=device),
    NormalParamExtractor(),
)

policy_module = TensorDictModule(
    actor_net, in_keys=["observation"], out_keys=["loc", "scale"]
)
policy_module = ProbabilisticActor(
    module=policy_module,
    spec=env.action_spec,
    in_keys=["loc", "scale"],
    distribution_class=IndependentNormal,
    return_log_prob=True,
    safe=False,
    # we'll need the log-prob for the numerator of the importance weights
)
value_net = nn.Sequential(
    nn.Linear(env.observation_spec["observation"].shape[-1], num_cells, device=device),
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
    critic_coeff=0.07,
    loss_critic_type="smooth_l1",
)


optim = torch.optim.Adam(loss_module.parameters(), lr)
"""scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optim, total_frames // frames_per_batch, 0.0
)"""
logs = defaultdict(list)
pbar = tqdm(total=total_frames)
eval_str = ""

actions_per_epoch = []
policy_params_per_epoch = []
advantage_per_epoch = []
advantage_std_per_epoch = []
# iterate over the collector until it reaches the total number of frames it was
# designed to collect:
for i, tensordict_data in enumerate(collector):
    # batch_process: compute advantages, save stats
    advantage_module(tensordict_data)
    advantage_per_epoch.append(abs(tensordict_data["advantage"]).mean().item())
    advantage_std_per_epoch.append(tensordict_data["advantage"].std().item())

    # pre_steps_log: save actions and policy params for plotting
    actions_per_epoch.append(tensordict_data["action"].squeeze(-1).cpu())
    td = policy_module(env.reset())
    policy_params_per_epoch.append((td["loc"].item(), td["scale"].item()))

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
    logs["reward"].append(tensordict_data["next", "reward"].mean().item())
    pbar.update(tensordict_data.numel())
    cum_reward_str = (
        f"average reward={logs['reward'][-1]: 4.4f} (init={logs['reward'][0]: 4.4f})"
    )
    logs["step_count"].append(tensordict_data["step_count"].max().item())
    stepcount_str = f"step count (max): {logs['step_count'][-1]}"
    logs["lr"].append(optim.param_groups[0]["lr"])
    lr_str = f"lr policy: {logs['lr'][-1]: 4.4f}"
    if i % 10 == 0:
        with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
            eval_rollout = env.rollout(100, policy_module)
            logs["eval reward"].append(eval_rollout["next", "reward"].mean().item())
            logs["eval reward (sum)"].append(
                eval_rollout["next", "reward"].sum().item()
            )
            logs["eval step_count"].append(eval_rollout["step_count"].max().item())
            eval_str = (
                f"eval cumulative reward: {logs['eval reward (sum)'][-1]: 4.4f} "
                f"(init: {logs['eval reward (sum)'][0]: 4.4f}), "
                f"eval step-count: {logs['eval step_count'][-1]}"
            )
            del eval_rollout
    pbar.set_description(", ".join([eval_str, cum_reward_str, stepcount_str, lr_str]))

print("advantage_per_epoch : ", advantage_per_epoch)
print("advantage_std_per_epoch : ", advantage_std_per_epoch)

plt.figure(figsize=(10, 10))
plt.plot(logs["reward"])
plt.title("training rewards (average)")
# plt.savefig("results.pdf")
plt.show()

a = torch.linspace(-3, 3, 200)
for epoch in [0, 19, 29, 39, 49]:
    loc, scale = policy_params_per_epoch[epoch]
    dist = IndependentNormal(torch.tensor([loc]), torch.tensor([scale]))
    curve = dist.log_prob(a.unsqueeze(-1)).exp()  # probability density value
    plt.plot(a, curve.detach(), label=f"epoch {epoch+1}")
    acts = actions_per_epoch[epoch]
    # dist.log_prob(acts).exp() = height of the dots
    plt.scatter(acts, dist.log_prob(acts.unsqueeze(-1)).exp().detach(), s=15)
plt.axvline(x=0.5, color="black", linestyle="--")
plt.xlim(-1, 1)
plt.legend()
# plt.savefig("prob_density_vs_action.pdf")
plt.show()
