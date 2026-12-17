#!/bin/bash
# Generic GPU runner: sbatch slurm/run_gpu.slurm src/baseline_ppl.py --model gpt2
#SBATCH --job-name=gpujob
#SBATCH --account=stf
#SBATCH --partition=gpu-l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out

set -e
S=${SCRATCH_DIR:-/gscratch/scrubbed/$USER}   # repo, env-detect/ and hf/ cache live here
export HF_HOME=$S/hf TOKENIZERS_PARALLELISM=false
cd $S/ai-text-detect-rewrite
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$S/env-detect/bin/python "$@"
