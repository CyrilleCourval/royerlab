#!/bin/bash
#SBATCH --array=0-5
#SBATCH --account=def-royb1501
#SBATCH --time=04:00:00
#SBATCH --partition=iq-royer-gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gpus=1
#SBATCH --output=/net/nfs-iq/data/cyrille/output/sweep-%A_%a.out

module load python/3.12
module load cuda/12.6
source .venv/bin/activate

python rl/sweep_parallel.py $SLURM_ARRAY_TASK_ID