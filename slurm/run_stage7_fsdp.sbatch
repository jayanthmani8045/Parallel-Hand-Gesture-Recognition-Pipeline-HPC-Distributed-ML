#!/bin/bash
#SBATCH --job-name=s7_fsdp
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/mani.j/hagrid_project/logs/stage7_fsdp_%j.out
#SBATCH --error=/scratch/mani.j/hagrid_project/logs/stage7_fsdp_%j.err

# Stage 7: Multi-GPU Training with PyTorch FSDP
# Originated from notebook: 07_fsdp_training.ipynb
# Note: Adjust --gres=gpu:N and --nproc_per_node=N for different GPU counts

module load anaconda3/2024.06
source activate hagrid

cd /scratch/mani.j/hagrid_project

# Detect number of GPUs allocated
NGPU=$(nvidia-smi -L | wc -l)
echo "Running FSDP with ${NGPU} GPU(s)"

torchrun --standalone --nproc_per_node=${NGPU} scripts/fsdp_train.py \
    --epochs 5 --batch_size 64
