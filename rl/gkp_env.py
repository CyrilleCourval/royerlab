import torch
from tensordict import TensorDict, TensorDictBase
import dynamiqs as dq

from torchrl.data import Composite, Unbounded
from torchrl.envs import EnvBase
from torchrl.envs.utils import check_env_specs
from utils import gkp_coeffs_n_0, gkp_coeffs_n_1
from channel import PhotonLossChannel, RandomDisplacementChannel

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
        P01 = torch.zeros(2, 2, dtype=torch.complex128, device=self.device)
        P10 = torch.zeros(2, 2, dtype=torch.complex128, device=self.device)
        self.P0[0, 0] = 1.0
        self.P1[1, 1] = 1.0
        P01[0, 1] = 1.0
        P10[1, 0] = 1.0

        if eps_ancilla > 0:
            rho_q_ancilla = (
                1 - eps_ancilla
            ) * self.P0 + eps_ancilla * 0.5 * torch.ones(
                2, 2, dtype=torch.complex128, device=self.device
            )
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
        self.obs_reset = torch.zeros(1, dtype=torch.float32, device=self.device)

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

    def _make_spec(self):
        self.observation_spec = Composite(
            observation=Unbounded(shape=(1,), dtype=torch.float32),
        )
        self.action_spec = Unbounded(shape=(4,), dtype=torch.float32)
        self.reward_spec = Unbounded(shape=(1,), dtype=torch.float32)

    def _reset(self, tensordict):
        batch = tensordict.batch_size if tensordict is not None else self.batch_size
        rho_in0 = torch.broadcast_to(
            self.rho0_reset, (*batch, 2 * self.N, 2 * self.N)
        ).clone()
        rho_in1 = torch.broadcast_to(
            self.rho1_reset, (*batch, 2 * self.N, 2 * self.N)
        ).clone()

        self.label = torch.randint(0, 2, (*batch, 1, 1), device=self.device).bool()
        self.rho_in = torch.where(
            self.label, rho_in0, rho_in1
        )  # |0L> if True, else |1L>

        self.t = 0
        self.obs = torch.broadcast_to(self.obs_reset, (*batch, 1)).clone()
        return TensorDict(
            {"observation": self.obs.clone()},
            batch_size=batch,
            device=self.device,
        )

    def _step(self, tensordict):
        batch = tensordict.batch_size
        if self.obs.shape != (*batch, 1):
            self.obs = torch.broadcast_to(self.obs_reset, (*batch, 1)).clone()
        action = tensordict["action"]  # [*batch, 4]
        # action = torch.zeros_like(action)

        theta = torch.tanh(action[..., 0]) * torch.pi
        phi = torch.tanh(action[..., 1]) * torch.pi
        beta_re = action[..., 2][..., None, None]
        beta_im = action[..., 3][..., None, None]

        c = torch.cos(theta / 2)
        s = torch.sin(theta / 2)

        Rq = torch.zeros(*batch, 2, 2, dtype=torch.complex128, device=self.device)
        Rq[..., 0, 0] = c
        Rq[..., 1, 1] = c
        Rq[..., 0, 1] = -1j * torch.exp(-1j * phi) * s
        Rq[..., 1, 0] = -1j * torch.exp(1j * phi) * s

        M1 = torch.exp(1j * 2**0.5 * beta_im / 2 * self.lambda_x) * self.I_osc
        M2 = torch.exp(-1j * 2**0.5 * beta_re / 2 * self.lambda_p) * self.I_osc

        D_beta = self.Ux @ M1 @ self.U_dagxUp @ M2 @ self.Up.conj().mT
        D_beta_neg = D_beta.conj().mT.contiguous()

        rot = torch.kron(self.I_osc, Rq)  # [*batch, 2N, 2N]
        ctrl_D = torch.kron(D_beta, self.I_qubit) @ (
            torch.kron(self.I_osc, self.P0) + torch.kron(D_beta_neg, self.P1)
        )

        U = ctrl_D @ rot

        rho_out = U @ self.rho_in @ U.conj().mT

        # probs to measure the qubit in |g> or |e> knowing the osc is in |0_L> or |1_L>
        pg = (self.Pg_q @ rho_out)[..., self.idx, self.idx].sum(-1, keepdim=True).real
        pe = (self.Pe_q @ rho_out)[..., self.idx, self.idx].sum(-1, keepdim=True).real

        rho_out_post_g = (self.Pg_q @ rho_out @ self.Pg_q) / (pg[..., None] + 1e-15)
        rho_out_post_e = (self.Pe_q @ rho_out @ self.Pe_q) / (pe[..., None] + 1e-15)

        # Measurement
        prob = torch.stack([pg[..., 0], pe[..., 0]], dim=-1)  # [batch, 2]

        # meas = False -> |g>, meas = True -> |e>
        meas = torch.multinomial(prob, num_samples=1, replacement=True)[..., 0].to(
            torch.bool
        )

        rho_post = rho_out_post_g.clone()
        rho_post[meas] = rho_out_post_e[meas]

        self.rho_in = self.loss_channel(rho_post)

        self.obs[..., 0] = meas.to(torch.float32)
        self.t += 1

        rho_post_np = rho_post.detach().cpu().numpy()
        rho_osc_np = dq.to_numpy(
            dq.ptrace(
                dq.asqarray(rho_post_np, dims=(self.N, 2)),
                keep=0,
            )
        ).copy()

        rho_osc = torch.tensor(rho_osc_np, dtype=torch.complex128, device=self.device)

        meas_fid = torch.where(self.label[..., 0], pg, pe)
        osc_fid = torch.where(
            self.label[..., 0],
            (
                self.osc_state_reset0[..., None].conj().mT
                @ rho_osc
                @ self.osc_state_reset0[..., None]
            ).real,
            (
                self.osc_state_reset1[..., None].conj().mT
                @ rho_osc
                @ self.osc_state_reset1[..., None]
            ).real,
        )

        done = torch.zeros(*batch, 1, dtype=torch.bool, device=self.device)
        done[..., 0] = self.t >= self.T
        # reward = (0.5 * (meas_fid + osc_fid[..., 0]).to(torch.float32))
        reward = meas_fid.to(torch.float32) * done.float()
        out = TensorDict(
            {
                "observation": self.obs.clone(),
                "reward": reward,
                "done": done,
                "terminated": done,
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
