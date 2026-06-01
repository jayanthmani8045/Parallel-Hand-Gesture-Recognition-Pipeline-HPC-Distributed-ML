#!/bin/bash
#SBATCH --job-name=s4_ml_training
#SBATCH --partition=courses
#SBATCH --nodes=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/mani.j/hagrid_project/logs/stage4_ml_%j.out
#SBATCH --error=/scratch/mani.j/hagrid_project/logs/stage4_ml_%j.err

# Stage 4: CPU-Based Parallel ML Training (Random Forest & XGBoost)
# Originated from notebook: 04_feature_engineering_parallel.ipynb

module load anaconda3/2024.06
source activate hagrid

cd /scratch/mani.j/hagrid_project

python scripts/stage4_ml_training.py
