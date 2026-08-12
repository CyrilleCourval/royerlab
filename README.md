# Reinforcement Learning of Ancilla Measurement Protocols for Bosonic Logical State Discrimination

This project uses reinforcement learning to learn ancilla-based measurement protocols for distinguishing bosonic logical states under noise. 
Training is implemented with PPO in TorchRL and uses a custom environment for GKP and cat encodings. 
The main focus is on the GKP encoding.

## Project structure

- `src/` : main source code
    - `ppo.py` : PPO training loop 
    - `env.py` : Quantum environment (Env)
    - `channel.py` : Noise channels (PhotonLossChannel, RandomDisplacementChannel)
    - `utils.py` : GKP and cat state coefficient calculations
    - `sweep.py` : Local sweep script 
    - `sweep_parallel.py` : SLURM array job for parameter sweeps
- `logs/` : TensorBoard training logs 

## Quick Start

### Clone repository : 
```bash
git clone https://github.com/CyrilleCourval/royerlab.git
```
### Setup (Windows) :
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
``` 
### Setup (Linux) : 
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training Parameters

The training function is `train(beta, alpha_cat, channel_gamma, a_disp, seed, T=5)` in `src/ppo.py` : 
- **`beta`** : GKP squeezing parameter. Works best at around 0.3.