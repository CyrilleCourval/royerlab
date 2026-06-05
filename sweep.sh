#!/bin/bash
#SBATCH --account=def-royb1501
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --output=sweep_%j.out

module load python/3.12
source .venv/bin/activate

python rl/sweep.py