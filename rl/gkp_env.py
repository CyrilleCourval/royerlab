import torch
from tensordict import TensorDict, TensorDictBase

from torchrl.data import Composite, Unbounded
from torchrl.envs import EnvBase
from utils import gkp_coeffs_n_0, gkp_coeffs_n_1
from channel import PhotonLossChannel, RandomDisplacementChannel
import dynamiqs as dq

# Goal : Minimize e_m = (p(0|1)+p(1|0))/2
# p(j|1) = Tr[|j><j|\otimes I U(|0><0|\otimes|0_L><0_L|)U^\dag]
# U is the transform to optimize

# U = [ctrl_qubit displacement_osc Rotation_qubit] N times
# Rotation in xy plane

# Ctrl D(beta) can be written as
# D(beta/2)*[|0><0|+|1><1|\otimes D(-beta/2)]


class GKP_Env(EnvBase):
    batch_locked = False

    def __init__(
        self,
        seed=None,
        device="cpu",
        N=20,
        T=5,
        j_max=4,
        beta=1,
        channel_gamma=0.1,
        channel_l_max=8,
        a_disp=1,
        eps_ancilla=0,
    ):
        super().__init__(device=device, batch_size=None)
        self.gen_params(
            N=N,
            T=T,
            j_max=j_max,
            beta=beta,
            channel_gamma=channel_gamma,
            channel_l_max=channel_l_max,
            a_disp=a_disp,
            eps_ancilla=eps_ancilla,
        )
        self._make_spec()
        if seed is None:
            seed = torch.empty((), dtype=torch.int64).random_().item()
        self.set_seed(seed)

    def gen_params(
        self,
        N,
        T,
        j_max,
        beta,
        channel_gamma=0.1,
        channel_l_max=8,
        a_disp=0,
        eps_ancilla=0,
    ) -> TensorDictBase:
        self.N = N
        self.T = T
        self.j_max = j_max
        self.beta = beta
        self.channel_gamma = channel_gamma
        self.channel_l_max = channel_l_max
        self.a_disp = a_disp
        self.eps_ancilla = eps_ancilla

        idx_for_a = torch.arange(1, self.N, device=self.device).float()
        a = torch.diag(torch.sqrt(idx_for_a), 1).to(torch.complex128)
        x = (a + a.conj().mT) / 2**0.5
        p = 1j * (a.conj().mT - a) / 2**0.5
        self.lambda_x, self.Ux = torch.linalg.eigh(x)
        self.lambda_p, self.Up = torch.linalg.eigh(p)
        self.U_dagxUp = self.Ux.conj().mT @ self.Up

        self.idx = torch.arange(0, 2 * self.N, device=self.device)

        self.I_osc = torch.eye(self.N, dtype=torch.complex128, device=self.device)
        self.I_qubit = torch.eye(2, dtype=torch.complex128, device=self.device)

        self.loss_channel = PhotonLossChannel(
            gamma=self.channel_gamma,
            l_max=self.channel_l_max,
            N=self.N,
            I_qubit=self.I_qubit,
        )
        self.rand_disp_channel = RandomDisplacementChannel(
            a=a_disp,
            N=self.N,
            I_qubit=self.I_qubit,
            Ux=self.Ux,
            Up=self.Up,
            lambda_p=self.lambda_p,
            lambda_x=self.lambda_x,
        )

        self.P0 = torch.zeros(2, 2, dtype=torch.complex128, device=self.device)
        self.P1 = torch.zeros(2, 2, dtype=torch.complex128, device=self.device)
        self.P0[0, 0] = 1.0
        self.P1[1, 1] = 1.0

        if eps_ancilla > 0:
            rho_q_ancilla = (1 - eps_ancilla) * self.P0 + eps_ancilla * self.P1
        else:
            rho_q_ancilla = self.P0

        self.coeffs0 = torch.as_tensor(
            gkp_coeffs_n_0(self.N - 1, j_max=j_max, beta=beta),
            dtype=torch.complex128,
            device=self.device,
        )
        self.coeffs1 = torch.as_tensor(
            gkp_coeffs_n_1(self.N - 1, j_max=j_max, beta=beta),
            dtype=torch.complex128,
            device=self.device,
        )
        self.obs_reset = torch.zeros(2, dtype=torch.float32, device=self.device)

        # self.qubit_state_reset = torch.zeros(
        #     2, dtype=torch.complex128, device=self.device
        # )
        # self.qubit_state_reset[0] = 1.0

        self.osc_state_reset0 = self.coeffs0 / torch.linalg.norm(
            self.coeffs0, keepdim=True
        )
        self.osc_state_reset1 = self.coeffs1 / torch.linalg.norm(
            self.coeffs1, keepdim=True
        )

        rho_osc0 = (
            self.osc_state_reset0[..., None]
            @ self.osc_state_reset0[..., None].conj().mT
        )  # [N, N]
        rho_osc1 = (
            self.osc_state_reset1[..., None]
            @ self.osc_state_reset1[..., None].conj().mT
        )  # [N, N]

        self.rho0_reset = torch.kron(rho_osc0, rho_q_ancilla)  # [2N, 2N]
        self.rho1_reset = torch.kron(rho_osc1, rho_q_ancilla)  # [2N, 2N]

        self.rho0_reset = self.loss_channel(self.rho0_reset)
        self.rho1_reset = self.loss_channel(self.rho1_reset)

        self.rho0_reset = self.rand_disp_channel(rho=self.rho0_reset)
        self.rho1_reset = self.rand_disp_channel(rho=self.rho1_reset)

        norm = torch.linalg.norm(0.5 * (self.rho0_reset - self.rho1_reset), ord="nuc")
        self.helstrom_success = 0.5 * (1.0 + norm)

        proj0_osc = (
            self.osc_state_reset0[..., None]
            @ self.osc_state_reset0[..., None].conj().mT
        )
        proj1_osc = (
            self.osc_state_reset1[..., None]
            @ self.osc_state_reset1[..., None].conj().mT
        )
        self.P0_o = torch.kron(proj0_osc, self.I_qubit)  # [2N, 2N]
        self.P1_o = torch.kron(proj1_osc, self.I_qubit)  # [2N, 2N]
        self.Pg_q = torch.kron(self.I_osc, self.P0)  # I_osc \otimes |g><g|
        self.Pe_q = torch.kron(self.I_osc, self.P1)  # I_osc \otimes |e><e|

        self.anc_reward_coeff = 1.0

    def _make_spec(self):
        self.observation_spec = Composite(
            observation=Unbounded(shape=(2,), dtype=torch.float32),
            actions_for_rnn=Unbounded(shape=(4,), dtype=torch.float32),
            reward_fid=Unbounded(shape=(1,), dtype=torch.float32),
            reward_ancilla=Unbounded(shape=(1,), dtype=torch.float32),
        )
        self.action_spec = Unbounded(shape=(4,), dtype=torch.float32)
        self.reward_spec = Unbounded(shape=(1,), dtype=torch.float32)

    def _reset(self, tensordict):
        batch = tensordict.batch_size if tensordict is not None else self.batch_size
        self.rho_in0 = torch.broadcast_to(
            self.rho0_reset, (*batch, 2 * self.N, 2 * self.N)
        ).clone()
        self.rho_in1 = torch.broadcast_to(
            self.rho1_reset, (*batch, 2 * self.N, 2 * self.N)
        ).clone()
        self.label = torch.randint(0, 2, (*batch, 1, 1), device=self.device).bool()
        self.t = 0
        self.obs = torch.broadcast_to(self.obs_reset, (*batch, 2)).clone()
        return TensorDict(
            {
                "observation": self.obs.clone(),
                "actions_for_rnn": torch.zeros((*batch, *self.action_spec.shape)),
                "reward_fid": torch.zeros(
                    *batch, 1, dtype=torch.float32, device=self.device
                ),
                "reward_ancilla": torch.zeros(
                    *batch, 1, dtype=torch.float32, device=self.device
                ),
            },
            batch_size=batch,
            device=self.device,
        )

    def _step(self, tensordict):
        batch = tensordict.batch_size
        if self.obs.shape != (*batch, 2):
            self.obs = torch.broadcast_to(self.obs_reset, (*batch, 2)).clone()
        action = tensordict["action"]  # [*batch, 4]
        # action = torch.zeros_like(action)

        theta = action[..., 0] * 2 * torch.pi
        phi = action[..., 1] * 2 * torch.pi
        beta_re = (2 * action[..., 2] - 1)[..., None, None] * 2
        beta_im = (2 * action[..., 3] - 1)[..., None, None] * 2

        c = torch.cos(theta / 2)
        s = torch.sin(theta / 2)

        Rq = torch.zeros(*batch, 2, 2, dtype=torch.complex128, device=self.device)
        Rq[..., 0, 0] = c
        Rq[..., 1, 1] = c
        Rq[..., 0, 1] = -1j * torch.exp(-1j * phi) * s
        Rq[..., 1, 0] = -1j * torch.exp(1j * phi) * s

        M1 = torch.exp(1j * 2**0.5 * beta_im / 2 * self.lambda_x) * self.I_osc
        M2 = torch.exp(-1j * 2**0.5 * beta_re / 2 * self.lambda_p) * self.I_osc

        phase_corr = torch.exp(
            -1j * beta_re * beta_im / 4
        )  # cancels e^{i beta_re*beta_im/4}
        D_beta = phase_corr * self.Ux @ M1 @ self.U_dagxUp @ M2 @ self.Up.conj().mT
        D_beta_neg = D_beta.conj().mT.contiguous()

        rot = torch.kron(self.I_osc, Rq)  # [*batch, 2N, 2N]
        ctrl_D = torch.kron(D_beta, self.I_qubit) @ (
            torch.kron(self.I_osc, self.P0) + torch.kron(D_beta_neg, self.P1)
        )

        U = ctrl_D @ rot

        rho_out0 = U @ self.rho_in0 @ U.conj().mT
        rho_out1 = U @ self.rho_in1 @ U.conj().mT

        # probs to measure the qubit in |g> or |e> knowing the osc is in |0_L> or |1_L>
        p0g = (self.Pg_q @ rho_out0)[..., self.idx, self.idx].sum(-1, keepdim=True).real
        p0e = (self.Pe_q @ rho_out0)[..., self.idx, self.idx].sum(-1, keepdim=True).real
        p1g = (self.Pg_q @ rho_out1)[..., self.idx, self.idx].sum(-1, keepdim=True).real
        p1e = (self.Pe_q @ rho_out1)[..., self.idx, self.idx].sum(-1, keepdim=True).real

        rho_out0_post_g = (self.Pg_q @ rho_out0 @ self.Pg_q) / (p0g[..., None] + 1e-15)
        rho_out0_post_e = (self.Pe_q @ rho_out0 @ self.Pe_q) / (p0e[..., None] + 1e-15)
        rho_out1_post_g = (self.Pg_q @ rho_out1 @ self.Pg_q) / (p1g[..., None] + 1e-15)
        rho_out1_post_e = (self.Pe_q @ rho_out1 @ self.Pe_q) / (p1e[..., None] + 1e-15)

        # Measurement
        prob0 = torch.stack([p0g[..., 0], p0e[..., 0]], dim=-1)  # [batch, 2]
        prob1 = torch.stack([p1g[..., 0], p1e[..., 0]], dim=-1)  # [batch, 2]

        sum0 = (prob0.clamp(min=0.0)).sum(-1, keepdim=True) + 1e-12
        sum1 = (prob1.clamp(min=0.0)).sum(-1, keepdim=True) + 1e-12

        prob0 = prob0 / sum0
        prob1 = prob1 / sum1

        # meas = 0 -> |g>, meas = 1 -> |e>
        meas0 = torch.multinomial(prob0, num_samples=1, replacement=True)[..., 0].to(
            torch.bool
        )
        meas1 = torch.multinomial(prob1, num_samples=1, replacement=True)[..., 0].to(
            torch.bool
        )

        rho_post0 = torch.where(
            meas0[..., None, None],
            rho_out0_post_e,
            rho_out0_post_g,
        )

        rho_post1 = torch.where(
            meas1[..., None, None],
            rho_out1_post_e,
            rho_out1_post_g,
        )

        self.rho_in0 = rho_post0
        self.rho_in1 = rho_post1

        meas_observed = torch.where(self.label[..., 0], meas1, meas0)

        self.t += 1

        self.obs[..., 0] = meas0.to(torch.float32)
        self.obs[..., 1] = meas1.to(torch.float32)

        done = torch.zeros(*batch, 1, dtype=torch.bool, device=self.device)
        done[..., 0] = self.t >= self.T

        correct = torch.zeros(*batch, 1, dtype=torch.float32, device=self.device)
        reward_fid = torch.zeros(*batch, 1, dtype=torch.float32, device=self.device)
        reward = torch.zeros(*batch, 1, dtype=torch.float32, device=self.device)

        # if self.t == self.T - 1:
        #     correct = self.anc_reward_coeff * 0.5 * (p0g + p1e).to(torch.float32)
        #     reward = reward + correct

        if self.t >= self.T:
            correct = self.anc_reward_coeff * 0.5 * (p0g + p1e).to(torch.float32)
            reward = reward + correct

            def torch_rho_to_dq(rho_torch, dims=None):
                state_np = rho_torch.detach().cpu().numpy()
                return dq.asqarray(state_np, dims=dims)

            rho_in0_dq = torch_rho_to_dq(self.rho_in0, dims=(self.N, 2))
            rho_in1_dq = torch_rho_to_dq(self.rho_in1, dims=(self.N, 2))
            rho0_osc = dq.ptrace(rho_in0_dq, keep=0)
            rho1_osc = dq.ptrace(rho_in1_dq, keep=0)

            rho0_osc = torch.from_numpy(rho0_osc.to_numpy().copy()).to(
                self.device, dtype=torch.complex128
            )
            rho1_osc = torch.from_numpy(rho1_osc.to_numpy().copy()).to(
                self.device, dtype=torch.complex128
            )
            fid0 = self.osc_state_reset0.conj() @ rho0_osc @ self.osc_state_reset0
            fid1 = self.osc_state_reset1.conj() @ rho1_osc @ self.osc_state_reset1
            reward_fid = 0.5 * (fid0.real + fid1.real)[..., None].to(torch.float32)
            reward = reward + reward_fid

        out = TensorDict(
            {
                "observation": self.obs.clone(),
                "actions_for_rnn": action,
                "reward": reward,
                "reward_fid": reward_fid,
                "reward_ancilla": correct,
                "done": done,
                "terminated": done,
                "states": torch.stack((self.rho_in0, self.rho_in1), -1),
            },
            batch_size=batch,
            device=self.device,
        )
        return out

    def _set_seed(self, seed: int | None) -> None:
        if seed is not None:
            torch.manual_seed(seed)
        self.seed = seed


# <0Lerror|0L> devrait être 0?
# rajouter erreur chaque step
# possibilité de rajouter des contraintes sur l'état final de l'oscillateur
# possibilité de rajouter un autre opérateur dans le step (perte photon à chaque step?)
# possibilité de rajouter des erreurs sur l'état initial de l'ancilla
# "" qudit au lieu de qubit |0 1 2> oscillateur (ben brock)
# faire varier T
# observation après n steps (à place de chaque step) Baptiste tres intéressé


# from torchrl.envs import TransformedEnv, BatchSizeTransform

# base_env = GKP_Env(
#     device=None,
#     N=60,
#     T=2,
#     j_max=5,
#     beta=0.3,
#     channel_gamma=0.5,
#     channel_l_max=8,
#     a_disp=0.3,
#     eps_ancilla=0.0,
# )
# env = TransformedEnv(base_env, BatchSizeTransform(batch_size=[100]))
# rollout_end = env.rollout(env.T)[:, -1]
# print(rollout_end[("next", "reward")].mean(), rollout_end[("next", "reward")].std())


# from matplotlib import pyplot as plt
# import dynamiqs as dq

# rho0_out, rho1_out = torch.split(rollout_end["next", "states"], 1, -1)
# rho0 = dq.ptrace(dq.asqarray(rho0_out[0, ..., 0], (60, 2)), 0)
# rho1 = dq.ptrace(dq.asqarray(rho1_out[0, ..., 0], (60, 2)), 0)
# dq.plot.wigner(rho0, xmax=60**0.5, ymax=60**0.5)
# dq.plot.wigner(rho1, xmax=60**0.5, ymax=60**0.5)
# dq.plot.wigner(rho0 - rho1)
# plt.show()
