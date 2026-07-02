import math
from dataclasses import dataclass
import torch
import torchrl
import tensordict as td

# https://arxiv.org/pdf/1806.02426


cst_norm = math.log(2 * torch.pi) / 2


def param_wrap(
    network: torch.nn.Module, network_inputs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    mu, pre_sigma = torch.chunk(network(torch.cat(network_inputs, -1)), 2, -1)
    return mu, torch.nn.functional.softplus(pre_sigma)


def normal_log_prob(
    x: torch.Tensor, network: torch.nn.Module, network_inputs: torch.Tensor
) -> torch.Tensor:
    mu, pre_sigma = torch.chunk(network(torch.cat(network_inputs, -1)), 2, -1)
    sigma = torch.nn.functional.softplus(pre_sigma)
    t0 = (x - mu) / sigma
    return -torch.sum(t0**2 / 2 + torch.log(sigma) + cst_norm, -1, True)


class MultiLinear(torch.nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.LazyLinear(in_dim),
            torch.nn.Softplus(),
            torch.nn.LazyLinear(in_dim),
            torch.nn.Softplus(),
            torch.nn.Linear(in_dim, out_dim),
        )

    def forward(self, x):
        return self.model(x)


class DVRL(torch.nn.Module):
    def __init__(
        self,
        K: int,
        obs_dim: int,
        act_dim: int,
        latent_dim: int,
        history_dim: int,
        device_RNN=None,
    ):
        super().__init__()
        self.device_RNN = device_RNN
        self.K = K
        self.latent_dim = latent_dim
        self.history_dim = history_dim
        self.obs_embed = torch.nn.LazyLinear(obs_dim)
        self.act_embed = torch.nn.LazyLinear(act_dim)
        self.latent_embed = torch.nn.LazyLinear(latent_dim)
        self.q_net = MultiLinear(history_dim + act_dim + obs_dim, 2 * latent_dim)
        self.p0_net = MultiLinear(history_dim + act_dim, 2 * latent_dim)
        self.p1_net = MultiLinear(history_dim + act_dim + latent_dim, 2 * obs_dim)
        self.normal = torch.distributions.Normal(
            torch.tensor(0.0, device=device_RNN), torch.tensor(1.0, device=device_RNN)
        )
        self.h_particle_GRU = torch.nn.GRU(
            history_dim + act_dim + obs_dim + latent_dim,
            history_dim,
            batch_first=True,
            device=device_RNN,
        )
        self.compact_GRU = torch.nn.GRU(
            1 + latent_dim + history_dim,
            history_dim,
            batch_first=True,
            device=device_RNN,
        )
        self.logSoftmax = torch.nn.LogSoftmax(-2)

    def forward(
        self, obs: torch.Tensor, act: torch.Tensor, particles_prev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Extract relevant information
        # weight_prev: *batch, K, 1
        # history_prev: *batch, K, history_dim
        weight_prev, history_prev = torch.split(
            particles_prev, [1, self.history_dim], -1
        )
        batch_shape, last_batch_dim = weight_prev.shape[:-2], weight_prev.dim() - 3
        # Embed the inputs
        obs_embed = torch.repeat_interleave(
            self.obs_embed(obs).unsqueeze(-2), self.K, -2
        )
        act_embed = torch.repeat_interleave(
            self.act_embed(act).unsqueeze(-2), self.K, -2
        )
        # Sample the previous history
        samples = (
            torch.distributions.categorical.Categorical(logits=weight_prev[..., 0])
            .sample((self.K,))
            .moveaxis(0, -1)
        )
        history_ix = torch.repeat_interleave(samples[..., None], self.history_dim, -1)
        history_prev_samples = torch.take_along_dim(history_prev, history_ix, -2)
        # Sample latent particles
        epsilon = self.normal.sample((*batch_shape, self.K, self.latent_dim))
        q_mu, q_pre_sigma = torch.chunk(
            self.q_net(torch.cat((history_prev_samples, obs_embed, act_embed), -1)),
            2,
            -1,
        )
        q_sigma = torch.nn.functional.softplus(q_pre_sigma)
        latent = torch.addcmul(q_mu, q_sigma, epsilon)
        latent_embed = self.latent_embed(latent)
        # Compute the new weights
        log_prob_p0 = normal_log_prob(
            latent, self.p0_net, (history_prev_samples, act_embed)
        )
        log_prob_p1 = normal_log_prob(
            obs.unsqueeze(-2),
            self.p1_net,
            (history_prev_samples, latent_embed, act_embed),
        )
        weight = (  # log of omega
            log_prob_p0
            + log_prob_p1
            + torch.sum(epsilon * epsilon / 2 + torch.log(q_sigma) + cst_norm, -1, True)
        )
        # weight = self.logSoftmax(log_prob_p0 + log_prob_p1 + q_logprob.sum(-1, True))
        # Compute the new history particles
        in_tensor0 = torch.cat(
            (history_prev_samples, obs_embed, act_embed, latent_embed), -1
        ).flatten(0, last_batch_dim)
        history_new = self.h_particle_GRU(in_tensor0)[0].unflatten(0, batch_shape)
        in_tensor1 = torch.cat((weight.exp(), latent_embed, history_new), -1).flatten(
            0, last_batch_dim
        )
        belief = self.compact_GRU(in_tensor1)[1][-1].unflatten(0, batch_shape)
        return belief, torch.cat((weight, history_new), -1)


class DVRLLoss(torchrl.objectives.LossModule):  # add to clippoloss
    @dataclass
    class _AcceptedKeys:
        particles = "particles"

    def forward(self, tensordict: td.TensorDictBase) -> td.TensorDictBase:
        weight = tensordict[self._tensor_keys.particles][..., 0]
        # loss = -torch.mean(torch.logsumexp(weight, -1))
        loss = -torch.mean(torch.logsumexp(-weight, -1))
        return td.TensorDict({"loss_DVRL": loss})
