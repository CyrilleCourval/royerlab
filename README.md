# Reinforcement Learning for GKP Logical-State Discrimination 

This repository implements reinforcement learning for discriminating bosonic logical states using ancilla measurements, with a primary focus on GKP encodings. The code simulates a qubit–oscillator system and trains a recurrent PPO policy to choose control actions (qubit rotations and oscillator displacements) that improve discrimination under realistic noise.

**Note**: support for cat-state encodings was added as a short exploratory extension. Cat-state training in this repository is less stable than the GKP implementation, and the current codebase has not produced reliable convergence for alpha_cat > 2.

## Key points

- Primary scientific focus: GKP logical-state discrimination with ancilla-based feedback.
- Secondary exploratory target: cat encodings (included for comparison; unstable for large amplitudes).
- Training uses PPO (TorchRL) with an LSTM-based recurrent policy to exploit measurement history.   

## Repository layout

- `src/`
  - `env.py` : environment modeling the qubit–oscillator system and task dynamics
  - `channel.py` : photon-loss and random-displacement channels
  - `utils.py` : GKP and cat state calculations
  - `ppo.py` : PPO training loop, policy architecture, and utilities
  - `sweep.py` / `sweep_parallel.py` : parameter-sweep scripts (local and SLURM)
  - `make_figs.py` : clean plot script for saved runs
- `logs/` : TensorBoard logs and per-run `config.json`
- `figures/` : example plot outputs
- `requirements.txt` : Python package requirements

## Installation

Clone and create a virtual environment, then install dependencies:

```bash
git clone https://github.com/CyrilleCourval/royerlab.git
cd royerlab
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Quick start

The training function is `train(beta, alpha_cat, channel_gamma, a_disp, seed, T)` in `src/ppo.py`. 

Example :

```python
from src.ppo import train

rewards, helstrom = train(
    beta=0.3,           # GKP squeezing (recommended ~0.3)
    alpha_cat=1.0,      # cat amplitude 
    channel_gamma=0.0,  # photon loss rate
    a_disp=0.0,         # random displacement amplitude
    seed=123,
    T=5,                # episode length
)
```

The function returns the reward trajectory and the Helstrom bound for the modeled state pair (stored in run metadata).

## Important practical notes

- This project was developed with the GKP encoding as the main target. The cat-state branch was an adaptation made under a short timeline and shows unstable behavior for larger amplitudes (alpha_cat &gt; 2).
- If you intend to reproduce cat-state results, start from small amplitudes (alpha_cat ≈ 1.0–1.2) and experiment with learning-rate, batch-size, and other PPO hyperparameters.
- Training is compute-intensive; use GPU when available (Torch/TorchRL will prefer CUDA if available and supported). If you have access to a supercomputer, the template for SLURM is already there.

## Parameters and outputs

- Key simulation parameters: `beta` (GKP squeezing), `alpha_cat` (cat amplitude), `channel_gamma` (photon-loss), `a_disp` (displacement), `T` (episode length), and `seed`.
- Per-run metadata are saved in the run folder under `logs/.../config.json` and include the Helstrom bound for reference.
- TensorBoard scalars (reward, losses, policy statistics) are saved to the run directory.

## Experimental relevance

The whole point of reinforcement learning is that it will learn on the fly wheter it's a simulation or an experimental setup. It is useless to train a model in simulation and exporting it in experiment, it is almost guaranteed to fail. Adapting this project to an experimental context will require one or two interns over a couple of months. 

## Representative results

![](figures/presentation/reward_no_error_page-0001.jpg)
This is the learning curve for a cat state with $\alpha_{\text{cat}}=1.1$.
## Limitations

- Cat-state support is exploratory and not yet robust for large amplitudes.
- The repository is a research prototype; additional engineering is required for production or direct experimental deployment.

