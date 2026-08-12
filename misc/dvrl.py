import math
from dataclasses import dataclass

import tensordict as td
import torch
import torchrl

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
    mu, sigma = network(*network_inputs)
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


class NormalModule(torch.nn.Module):
    def __init__(self, hidden_model):
        super().__init__()
        self.model = hidden_model

    def forward(self, *x):
        q_mu, q_pre_sigma = torch.chunk(self.model(torch.cat(x, -1)), 2, -1)
        return q_mu, torch.nn.functional.softplus(q_pre_sigma)


class DVRL(torch.nn.Module):
    def __init__(
        self,
        K: int,
        obs_dim: int,
        act_dim: int,
        latent_dim: int,
        history_dim: int,
        ess_resample: float = 0.5,
        device_RNN=None,
    ):
        super().__init__()
        self.device_RNN = device_RNN
        self.K = K
        self.check_resample = bool(ess_resample)
        self.resample_limit = math.log(K * ess_resample) if ess_resample else 0
        self.latent_dim = latent_dim
        self.history_dim = history_dim
        self.obs_embed = torch.nn.LazyLinear(obs_dim)
        self.act_embed = torch.nn.LazyLinear(act_dim)
        self.latent_embed = torch.nn.LazyLinear(latent_dim)
        self.q_net = NormalModule(
            MultiLinear(history_dim + act_dim + obs_dim, 2 * latent_dim)
        )
        self.p0_net = NormalModule(MultiLinear(history_dim + act_dim, 2 * latent_dim))
        self.p1_net = NormalModule(
            MultiLinear(history_dim + act_dim + latent_dim, 2 * obs_dim)
        )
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
        if ess_resample:
            self.sample_func = lambda w: self.systematic_sample(
                w, math.log(K * ess_resample)
            )
        else:
            # This is the default implementation in the article
            self.sample_func = self.multinomial_sample

    @staticmethod
    def systematic_sample(weight_prev, resample_limit):
        K = weight_prev.shape[-2]
        log_effective_sample_size = 2 * torch.logsumexp(
            weight_prev, -2
        ) - torch.logsumexp(2 * weight_prev, -2)
        do_resample = log_effective_sample_size < resample_limit
        cdf = torch.cumsum(torch.softmax(weight_prev, -2), -2)[..., 0]
        arange = torch.arange(K, device=weight_prev.device)
        u = (
            torch.rand(*weight_prev.shape[:-2], 1, device=weight_prev.device) + arange
        ) / K
        resampled_ix = torch.searchsorted(cdf, u).clamp_max(K - 1)
        identity_ix = arange.expand(resampled_ix.shape)
        samples = torch.where(do_resample, resampled_ix, identity_ix)
        prior = torch.take_along_dim(
            torch.log_softmax(weight_prev[..., 0], -2), samples, -1
        )
        prior_adjust = torch.where(
            do_resample, torch.zeros((1,), device=weight_prev.device), prior
        )[..., None]
        return samples, prior_adjust

    @staticmethod
    def multinomial_sample(weight_prev):
        K = weight_prev.shape[-2]
        samples = (
            torch.distributions.categorical.Categorical(logits=weight_prev[..., 0])
            .sample((K,))
            .moveaxis(0, -1)
        )
        prior_adjust = torch.zeros((1,))
        return samples, prior_adjust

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
        samples, prior_adjust = self.sample_func(weight_prev)
        history_ix = torch.repeat_interleave(samples[..., None], self.history_dim, -1)
        history_prev_samples = torch.take_along_dim(history_prev, history_ix, -2)
        # Sample latent particles
        epsilon = self.normal.sample((*batch_shape, self.K, self.latent_dim))
        q_mu, q_sigma = self.q_net(history_prev_samples, obs_embed, act_embed)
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
        log_prob_q = -torch.sum(
            epsilon * epsilon / 2 + torch.log(q_sigma) + cst_norm, -1, True
        )
        log_weight = log_prob_p0 + log_prob_p1 - log_prob_q + prior_adjust
        # Compute the new history particles
        in_tensor0 = torch.cat(
            (history_prev_samples, obs_embed, act_embed, latent_embed), -1
        ).flatten(0, last_batch_dim)
        history_new = self.h_particle_GRU(in_tensor0)[0].unflatten(0, batch_shape)
        in_tensor1 = torch.cat(
            (torch.softmax(log_weight, -1), latent_embed, history_new), -1
        ).flatten(0, last_batch_dim)
        belief = self.compact_GRU(in_tensor1)[1][-1].unflatten(0, batch_shape)
        return belief, torch.cat((log_weight, history_new), -1)


class DVRLLoss(torchrl.objectives.LossModule):
    @dataclass
    class _AcceptedKeys:
        particles = "particles"

    def forward(self, tensordict: td.TensorDictBase) -> td.TensorDictBase:
        weight = tensordict[self._tensor_keys.particles][..., 0]
        loss = -torch.mean(torch.logsumexp(weight, -1))
        return td.TensorDict({"loss_DVRL": loss})
