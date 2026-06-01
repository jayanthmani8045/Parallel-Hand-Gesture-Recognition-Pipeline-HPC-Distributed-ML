#!/bin/bash
#SBATCH --job-name=s5_single_gpu
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/mani.j/hagrid_project/logs/stage5_singlegpu_%j.out
#SBATCH --error=/scratch/mani.j/hagrid_project/logs/stage5_singlegpu_%j.err

# Stage 5: Single-GPU Baseline with Mixed Precision (FP32 vs AMP)
# Originated from notebook: 05_single_gpu_baseline.ipynb

module load anaconda3/2024.06
source activate hagrid

cd /scratch/mani.j/hagrid_project

python scripts/stage5_single_gpu.py
