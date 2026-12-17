#!/bin/bash
# Usage:
#   sbatch slurm/train_detector.slurm                          # stf L40S
#   sbatch -p ckpt-all slurm/train_detector.slurm              # preemptible, auto-requeue
#   sbatch slurm/train_detector.slurm --limit 2000 --out checkpoints/debug   # smoke test
#SBATCH --job-name=detector
#SBATCH --account=stf
#SBATCH --partition=gpu-l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out

set -e
S=${SCRATCH_DIR:-/gscratch/scrubbed/$USER}   # repo, env-detect/ and hf/ cache live here
export HF_HOME=$S/hf
export TOKENIZERS_PARALLELISM=false
cd $S/ai-text-detect-rewrite
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$S/env-detect/bin/python src/train_detector.py "$@"
