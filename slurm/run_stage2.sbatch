#!/bin/bash
#SBATCH --job-name=s2_augmentation
#SBATCH --partition=courses
#SBATCH --nodes=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/mani.j/hagrid_project/logs/stage2_augment_%j.out
#SBATCH --error=/scratch/mani.j/hagrid_project/logs/stage2_augment_%j.err

# Stage 2: Parallel Data Augmentation with Multiprocessing
# Originated from notebook: 02_augmentation_multiprocessing.ipynb

module load anaconda3/2024.06
source activate hagrid

cd /scratch/mani.j/hagrid_project

python scripts/stage2_augmentation.py
