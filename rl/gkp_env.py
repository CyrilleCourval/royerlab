import torch
from tensordict import TensorDict, TensorDictBase

from torchrl.data import Composite, Unbounded
from torchrl.envs import (
    EnvBase,
)
from torchrl.envs.utils import check_env_specs
from utils import gkp_coeffs_n_0, gkp_coeffs_n_1

# Goal : Minimize e_m = (p(0|1)+p(1|0))/2
# p(j|1) = Tr[|j><j|\otimes I U(|0><0|\otimes|0_L><0_L|)U^\dag]
# U is the transform to optimize

# U = [ctrl_qubit displacement_osc Rotation_qubit] N times
# Rotation in xy plane

# Ctrl D(beta) can be written as
# D(beta/2)*[|0><0|+|1><1|\otimes D(-beta/2)]


class GKP_Env(EnvBase):
    batch_locked = False

    def __init__(self, seed=None, device="cpu", N=20, T=5, j_max=3, beta=1):
        super().__init__(device=device, batch_size=None)
        self.gen_params(N=N, T=T, j_max=j_max, beta=beta)
        self._make_spec()
        if seed is None:
            seed = torch.empty((), dtype=torch.int64).random_().item()
        self.set_seed(seed)

    def gen_params(self, N, T, j_max, beta) -> TensorDictBase:
        self.N = N
        self.T = T
        idx = torch.arange(1, self.N, device=self.device).float()
        a = torch.diag(torch.sqrt(idx), 1).to(torch.complex128)
        x = (a + a.conj().mT) / 2**0.5
        p = 1j * (a.conj().mT - a) / 2**0.5
        self.lambda_x, self.Ux = torch.linalg.eigh(x)
        self.lambda_p, self.Up = torch.linalg.eigh(p)
        self.U_dagxUp = self.Ux.conj().mT @ self.Up

        self.I_osc = torch.eye(self.N, dtype=torch.complex128, device=self.device)
        self.I_qubit = torch.eye(2, dtype=torch.complex128, device=self.device)

        self.P0 = torch.zeros(2, 2, dtype=torch.complex128, device=self.device)
        self.P1 = torch.zeros(2, 2, dtype=torch.complex128, device=self.device)
        self.P0[0, 0] = 1.0
        self.P1[1, 1] = 1.0

        self.coeffs0 = torch.as_tensor(
            gkp_coeffs_n_0(self.N - 1, j_max=j_max, beta=beta), dtype=torch.complex128
        )
        self.coeffs1 = torch.as_tensor(
            gkp_coeffs_n_1(self.N - 1, j_max=j_max, beta=beta), dtype=torch.complex128
        )

        self.obs_update = torch.zeros(2, dtype=torch.float32, device=self.device)
        self.obs_update[1] = 1
        self.obs_reset = torch.zeros(
            self.T + 1, dtype=torch.float32, device=self.device
        )
        self.obs_reset[..., 0] = 1

        self.qubit_state_reset = torch.zeros(
            2, dtype=torch.complex128, device=self.device
        )
        self.qubit_state_reset[0] = 1.0 + 0.0j
        osc_state_reset0 = self.coeffs0.to(self.device)  # [N]
        osc_state_reset0 /= torch.linalg.norm(osc_state_reset0, keepdim=True)
        osc_state_reset1 = self.coeffs1.to(self.device)  # [N]
        osc_state_reset1 /= torch.linalg.norm(osc_state_reset1, keepdim=True)
        psi0 = torch.kron(osc_state_reset0, self.qubit_state_reset)[..., None]
        psi1 = torch.kron(osc_state_reset1, self.qubit_state_reset)[..., None]
        self.rho0_reset = psi0 @ psi0.conj().mT
        self.rho1_reset = psi1 @ psi1.conj().mT
        self.P0_q = torch.kron(self.I_osc, self.P0)  # [2N, 2N]
        self.P1_q = torch.kron(self.I_osc, self.P1)  # [2N, 2N]
        self.P0_o = torch.kron(
            osc_state_reset0[..., None] @ osc_state_reset0[..., None].mT, self.I_qubit
        )  # [2N, 2N]
        self.P1_o = torch.kron(
            osc_state_reset1[..., None] @ osc_state_reset1[..., None].mT, self.I_qubit
        )  # [2N, 2N]
        self.I_osc_qubit = torch.kron(self.I_osc, self.I_qubit)  # [2N, 2N]

    def _make_spec(self):
        self.observation_spec = Composite(
            observation=Unbounded(shape=(self.T + 1,), dtype=torch.float32),
        )
        self.action_spec = Unbounded(shape=(4,), dtype=torch.float32)
        self.reward_spec = Unbounded(shape=(1,), dtype=torch.float32)

    def _reset(self, tensordict):
        batch = tensordict.batch_size if tensordict is not None else self.batch_size
        self.rho_in0 = torch.broadcast_to(
            self.rho0_reset, (*batch, 2 * self.N, 2 * self.N)
        ).clone()  # [*batch, 2*N, 2*N]
        self.rho_in1 = torch.broadcast_to(
            self.rho1_reset, (*batch, 2 * self.N, 2 * self.N)
        ).clone()  # [*batch, 2*N, 2*N]
        self.t = 0
        self.obs = torch.broadcast_to(self.obs_reset, (*batch, self.T + 1)).clone()

        return TensorDict(
            {
                "observation": self.obs.clone(),
            },  # [batch, T]
            batch_size=batch,
            device=self.device,
        )

    def _step(self, tensordict):
        batch = tensordict.batch_size
        action = tensordict["action"]  # [*batch, 4]
        # action = torch.zeros_like(action)

        theta = torch.tanh(action[..., 0]) * torch.pi  # [*batch]
        phi = torch.tanh(action[..., 1]) * torch.pi  # [*batch]
        beta_re = action[..., 2]  # [*batch]
        beta_im = action[..., 3]  # [*batch]
        beta_re = beta_re[..., None, None]  # [*batch, 1, 1]
        beta_im = beta_im[..., None, None]  # [*batch, 1, 1]

        c = torch.cos(theta / 2)  # [*batch]
        s = torch.sin(theta / 2)  # [*batch]

        Rq = torch.zeros(
            *batch, 2, 2, dtype=torch.complex128, device=self.device
        )  # [*batch, 2, 2]
        Rq[..., 0, 0] = c
        Rq[..., 1, 1] = c
        Rq[..., 0, 1] = -1j * torch.exp(-1j * phi) * s
        Rq[..., 1, 0] = -1j * torch.exp(1j * phi) * s

        M1 = (
            torch.exp(1j * 2**0.5 * beta_im / 2 * self.lambda_x) * self.I_osc
        )  # [*batch, N, N]
        M2 = (
            torch.exp(-1j * 2**0.5 * beta_re / 2 * self.lambda_p) * self.I_osc
        )  # [*batch, N, N]

        M1_neg = M1.conj().mT  # [*batch, N, N]
        M2_neg = M2.conj().mT

        D_beta = self.Ux @ M1 @ self.U_dagxUp @ M2 @ self.Up.conj().mT  # [*batch, N, N]
        D_beta_neg = (
            self.Ux @ M1_neg @ self.U_dagxUp @ M2_neg @ self.Up.conj().mT
        )  # [*batch, N, N]

        rot = torch.kron(self.I_osc, Rq)  # [*batch, 2*N, 2*N]
        ctrl_D = torch.kron(D_beta, self.I_qubit) @ (
            torch.kron(self.I_osc, self.P0) + torch.kron(D_beta_neg, self.P1)
        )  # [*batch, 2*N, 2*N]

        U = ctrl_D @ rot  # [*batch, 2*N, 2*N]

        rho_out0 = U @ self.rho_in0 @ U.conj().mT
        rho_out1 = U @ self.rho_in1 @ U.conj().mT

        self.rho_in0 = rho_out0  # update rho for next step
        self.rho_in1 = rho_out1

        self.obs[..., self.t : self.t + 2] = self.obs_update
        self.t += 1

        # p(j|1) = Tr[|j><j|\otimes I U(|0><0|\otimes|0_L><0_L|)U^\dag]
        idx = torch.arange(0, 2 * self.N)
        p00 = (self.P0_o @ rho_out0)[..., idx, idx].sum(-1, keepdim=True).real  # trace
        p11 = (self.P1_o @ rho_out1)[..., idx, idx].sum(-1, keepdim=True).real  # trace
        correct = p00 + p11
        done = self.obs[..., -1:].bool().repeat(*batch, 1)
        reward = (correct * done.float()).to(torch.float32)
        out = TensorDict(
            {
                "observation": self.obs.repeat(*batch, 1),  # [batch, T + 1]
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


env = GKP_Env()
check_env_specs(env)
