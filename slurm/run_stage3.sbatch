#!/bin/bash
#SBATCH --job-name=s3_eda_features
#SBATCH --partition=courses
#SBATCH --nodes=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/mani.j/hagrid_project/logs/stage3_features_%j.out
#SBATCH --error=/scratch/mani.j/hagrid_project/logs/stage3_features_%j.err

# Stage 3: EDA & Parallel Feature Engineering
# Originated from notebook: 03_eda_visualization.ipynb and 04_feature_engineering_parallel.ipynb

module load anaconda3/2024.06
source activate hagrid

cd /scratch/mani.j/hagrid_project

python scripts/stage3_eda_features.py
