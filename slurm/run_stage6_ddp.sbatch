#!/bin/bash
#SBATCH --job-name=s6_ddp
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/mani.j/hagrid_project/logs/stage6_ddp_%j.out
#SBATCH --error=/scratch/mani.j/hagrid_project/logs/stage6_ddp_%j.err

# Stage 6: Multi-GPU Training with PyTorch DDP
# Originated from notebook: 06_ddp_training.ipynb
# Note: Adjust --gres=gpu:N and --nproc_per_node=N for different GPU counts

module load anaconda3/2024.06
source activate hagrid

cd /scratch/mani.j/hagrid_project

# Detect number of GPUs allocated
NGPU=$(nvidia-smi -L | wc -l)
echo "Running DDP with ${NGPU} GPU(s)"

# Strong scaling run
torchrun --standalone --nproc_per_node=${NGPU} scripts/ddp_train.py \
    --epochs 5 --batch_size 64

# Weak scaling run (adjust train_fraction based on GPU count)
# 1 GPU: 0.25, 2 GPUs: 0.50, 4 GPUs: 1.0
if [ ${NGPU} -eq 1 ]; then FRAC=0.25; fi
if [ ${NGPU} -eq 2 ]; then FRAC=0.50; fi
if [ ${NGPU} -eq 4 ]; then FRAC=1.0; fi

echo "Running DDP weak scaling with fraction=${FRAC}"
torchrun --standalone --nproc_per_node=${NGPU} scripts/ddp_train.py \
    --epochs 5 --batch_size 64 --train_fraction ${FRAC}
