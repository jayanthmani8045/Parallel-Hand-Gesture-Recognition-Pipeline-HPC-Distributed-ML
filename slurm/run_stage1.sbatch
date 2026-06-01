#!/bin/bash
#SBATCH --job-name=s1_dask_loading
#SBATCH --partition=courses
#SBATCH --nodes=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/mani.j/hagrid_project/logs/stage1_dask_%j.out
#SBATCH --error=/scratch/mani.j/hagrid_project/logs/stage1_dask_%j.err

# Stage 1: Parallel Data Loading with Dask
# Originated from notebook: 01_data_loading_dask.ipynb

module load anaconda3/2024.06
source activate hagrid

cd /scratch/mani.j/hagrid_project

python scripts/stage1_dask_loading.py
