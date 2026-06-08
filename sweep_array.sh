#!/bin/bash
#SBATCH --array=0-9 
#SBATCH --account=def-royb1501
#SBATCH --time=04:00:00
#SBATCH --gpus=a100_3g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=output/sweep-%A_%a.out

module load python/3.12
module load cuda/12.6
source .venv/bin/activate

python rl/sweep_parallel.py $SLURM_ARRAY_TASK_ID