# Parallel Hand Gesture Recognition Using HaGRID

**High Performance Parallel Machine Learning & AI (CSYE7105) — Northeastern University, Spring 2026**

An end-to-end, fully parallelized ML/DL pipeline that classifies three hand gestures (**Fist, Palm, Stop**) from the large-scale [HaGRID](https://github.com/hukenovs/hagrid) dataset (94,521 FullHD images, ~123 GB). The pipeline spans CPU-based data processing and traditional ML through multi-GPU deep learning, with rigorous speedup, parallel-efficiency, and strong/weak-scaling analysis at every stage on the Northeastern **Explorer** HPC cluster.

> Six parallelization paradigms in one pipeline: **Dask**, **Python multiprocessing**, **Joblib-parallel scikit-learn/XGBoost**, **mixed-precision (AMP)**, **PyTorch DDP**, and **PyTorch FSDP** — benchmarked against serial baselines and analyzed with Amdahl's Law.

---

## Key Results

| Stage | Technique | Best Speedup | Efficiency | Notes |
|---|---|---|---|---|
| Data loading | Dask (28 workers) | **10.4×** | 37% | I/O-bound; disk bandwidth saturates |
| Augmentation | multiprocessing.Pool (14) | **2.9×** | 20% | IPC overhead dominates light compute |
| Feature extraction (HOG) | multiprocessing.Pool (28) | **19.9×** | 71% | Compute-bound; best CPU scaling |
| Random Forest | Joblib / `n_jobs=28` | **24.7×** | 88% | Embarrassingly parallel trees |
| XGBoost | `n_jobs=28` | **13.9×** | 49% | Boosting is partly sequential |
| Single-GPU AMP | torch.amp | 1.20× | — | 44% GPU memory savings vs FP32 |
| DDP (4× P100) | DistributedDataParallel | **3.54×** | 88% | 634 img/s, ~96% accuracy |
| FSDP (4× P100) | FullyShardedDataParallel | 2.68× | — | ~5% lower memory, lower throughput |

**Deep learning (96.8% accuracy) vastly outperformed traditional ML (42–53%)**, confirming why CNNs are necessary for spatial image features.

---

## Repository Structure

```
hagrid_project/
├── notebooks/
│   ├── 00_setup_env.ipynb                  # Environment + data download/verification
│   ├── 01_data_loading_dask.ipynb          # Stage 1 — Dask parallel image loading & resizing
│   ├── 02_augmentation_multiprocessing.ipynb  # Stage 2 — multiprocessing augmentation
│   ├── 03_eda_visualization.ipynb          # Stage 3 — EDA & visualization
│   ├── 04_feature_engineering_parallel.ipynb  # Stage 3 — parallel HOG + color features
│   ├── 05_single_gpu_baseline.ipynb        # Stage 5 — ResNet50 FP32 vs AMP (single GPU)
│   ├── 06_ddp_training.ipynb               # Stage 6 — multi-GPU DDP training
│   └── 07_fsdp_training.ipynb              # Stage 7 — multi-GPU FSDP training
├── scripts/
│   ├── ddp_train.py                        # Standalone DDP script (launched via torchrun)
│   └── fsdp_train.py                       # Standalone FSDP script
├── data/                                   # Raw + processed dataset (gitignored)
├── outputs/                                # Timing CSVs, saved .npy arrays, feature matrices
├── models/                                 # Saved ML/DL checkpoints
├── figures/                                # EDA plots & performance graphs
└── logs/                                   # SLURM job logs
```

---

## Dataset

[**HaGRID** (HAnd Gesture Recognition Image Dataset)](https://github.com/hukenovs/hagrid) — 554,800+ FullHD (1920×1080) RGB images across 18 classes. This project uses three classes:

| Class | Images | Share |
|---|---|---|
| Fist | 31,543 | 33.4% |
| Palm | 31,710 | 33.5% |
| Stop | 31,268 | 33.1% |
| **Total** | **94,521** | **100%** |

~123 GB raw on disk. After resizing to 224×224: 14.23 GB (uint8) / 56.91 GB (float32 augmented).

**Download:**
```bash
cd data/
wget -O fist.zip "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid/hagrid_dataset_new_554800/hagrid_dataset/fist.zip"
wget -O palm.zip "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid/hagrid_dataset_new_554800/hagrid_dataset/palm.zip"
wget -O stop.zip "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid/hagrid_dataset_new_554800/hagrid_dataset/stop.zip"
unzip 'fist.zip' && unzip 'palm.zip' && unzip 'stop.zip'
```

---

## Setup

Built and run with a Conda environment on the Explorer cluster (Python 3.10).

```bash
module load anaconda3/2024.06

conda create -n hagrid python=3.10 -y
conda activate hagrid

# PyTorch with CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Remaining packages
pip install scikit-learn xgboost dask distributed \
    matplotlib seaborn pandas numpy Pillow scikit-image \
    joblib tqdm jupyterlab ipykernel bokeh

# Register the Jupyter kernel
python -m ipykernel install --user --name hagrid --display-name "HaGRID (Python 3.10)"
```

**Verify:**
```bash
python -c "
import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')
import sklearn, xgboost, dask
print(f'scikit-learn: {sklearn.__version__}, XGBoost: {xgboost.__version__}, Dask: {dask.__version__}')
"
```

**Tested versions:** Python 3.10 · PyTorch 2.7.1+cu118 · scikit-learn 1.7.2 · XGBoost 3.2.0 · Dask 2026.3.0

---

## Pipeline Stages

Each stage is benchmarked against a serial baseline; wall-clock time, speedup (T₁/Tₚ), and parallel efficiency (Speedup/p) are recorded.

**Stage 1 — Parallel Data Loading (Dask).** Loads, decodes, and resizes all images to 224×224 using Dask Bag, distributing each image as an independent task across workers. Profiled with `ProgressBar`, `Profiler`, and `ResourceProfiler`. Benchmarked at 2/4/8/14/28 workers. *I/O-bound: 10.4× at 28 workers.*

**Stage 2 — Parallel Augmentation (multiprocessing).** Random flips, ±15° rotation, brightness/contrast/saturation/sharpness jitter, and Gaussian blur via `multiprocessing.Pool` with `chunksize=500` to cut IPC overhead. *Plateaus ~2.9× as lightweight compute is dominated by serialization.*

**Stage 3 — EDA & Parallel Feature Engineering.** Class distributions, sample grids, resolution/aspect-ratio stats, per-channel pixel intensity distributions, and a color-feature correlation heatmap. Extracts HOG descriptors (6,084-dim) + color statistics (10 features) per image with `multiprocessing.Pool`. *Best CPU scaling: 19.9× at 28 workers, 71% efficiency.*

**Stage 4 — CPU-Parallel ML Training.** Random Forest (scikit-learn, 200 trees) and XGBoost (100 estimators, histogram-based) trained at `n_jobs` = 1/2/4/8/14/28; Joblib backends (loky/threading/multiprocessing) compared for RF. *RF 24.7× / 88%; XGBoost 13.9× / 49%.*

**Stage 5 — Single-GPU Baseline (AMP).** Fine-tunes ResNet50 (ImageNet-pretrained) on one Tesla P100, comparing FP32 vs Automatic Mixed Precision (`torch.amp`). This is the T₁ reference for GPU scaling. *AMP: 1.20× faster, 44% less memory, +0.7% accuracy.*

**Stage 6 — Multi-GPU DDP.** `DistributedDataParallel` with NCCL backend, `DistributedSampler`, AllReduce gradient sync; launched via `torchrun` on 1/2/4 GPUs, plus a weak-scaling experiment. *3.54× at 4 GPUs, 88% efficiency, 634 img/s.*

**Stage 7 — Multi-GPU FSDP.** `FullyShardedDataParallel` with `size_based_auto_wrap_policy`, sharding parameters/gradients/optimizer states across GPUs. Directly compared to DDP on throughput, memory, and communication overhead. *Modest ~5% memory savings; lower throughput than DDP for ResNet50-scale models.*

---

## How to Run

### Notebooks (interactive, on JupyterLab)
Run `00`–`07` in order using the `hagrid` kernel.
- **CPU stages (00–04):** partition `short`, 28 CPUs, 64 GB RAM
- **GPU stages (05–07):** partition `courses-gpu`, GPU node, 64 GB RAM

### Distributed training scripts (SLURM / torchrun)

```bash
# DDP — 4 GPUs, strong scaling
torchrun --nproc_per_node=4 scripts/ddp_train.py

# FSDP — 4 GPUs
torchrun --nproc_per_node=4 scripts/fsdp_train.py
```

Submit as SLURM jobs targeting the GPU node for CPU/GPU stages respectively.

---

## Detailed Results

**Stage 1 — Dask data loading (serial: 4,533.92 s)**

| Workers | Time (s) | Speedup | Efficiency |
|---|---|---|---|
| 2  | 2,906.41 | 1.56 | 0.78 |
| 4  | 1,856.60 | 2.44 | 0.61 |
| 8  | 1,015.78 | 4.46 | 0.56 |
| 14 | 658.58   | 6.88 | 0.49 |
| 28 | 435.51   | 10.41 | 0.37 |

**Stage 3 — HOG feature extraction (serial: 1,174.05 s)**

| Workers | Time (s) | Speedup | Efficiency |
|---|---|---|---|
| 2  | 604.52 | 1.94 | 0.97 |
| 4  | 311.30 | 3.77 | 0.94 |
| 8  | 156.46 | 7.50 | 0.94 |
| 14 | 95.99  | 12.23 | 0.87 |
| 28 | 59.10  | 19.87 | 0.71 |

**Stage 4 — CPU ML training (28 cores)**

| Model | Speedup | Efficiency | Test Accuracy |
|---|---|---|---|
| Random Forest | 24.69× | 88% | 41.93% |
| XGBoost | 13.85× | 49% | 52.99% |

**Stage 5 — Single-GPU FP32 vs AMP**

| Mode | Time (s) | Throughput | Peak Mem | Accuracy |
|---|---|---|---|---|
| FP32 | 1,982.43 | 177.9 img/s | 5.88 GB | 95.91% |
| AMP  | 1,653.43 | 213.7 img/s | 3.27 GB | 96.62% |

**Stage 6/7 — DDP vs FSDP**

| Method | GPUs | Time (s) | Throughput | Mem/GPU | Accuracy |
|---|---|---|---|---|---|
| DDP  | 1 | 1,977.32 | 177.9 img/s | 5.98 GB | 95.88% |
| DDP  | 2 | 1,021.11 | 344.9 img/s | 5.98 GB | 96.18% |
| DDP  | 4 | 558.60   | 634.2 img/s | 5.98 GB | 96.04% |
| FSDP | 2 | 1,100.39 | 319.8 img/s | 5.75 GB | 96.36% |
| FSDP | 4 | 737.09   | 490.3 img/s | 5.68 GB | 96.81% |

---

## Scaling Analysis

Three distinct regimes emerged, all consistent with **Amdahl's Law** (the serial fraction caps maximum speedup):

- **I/O-bound** (Stage 1): diminishing returns as disk bandwidth saturates.
- **Communication-bound** (Stage 2): plateaus when IPC overhead dominates light per-task compute.
- **Compute-bound** (Stages 3, 4-RF, 6-DDP): near-linear scaling.

**DDP vs FSDP takeaway:** for ResNet50-scale models, DDP wins on throughput (634 vs 490 img/s at 4 GPUs); FSDP's memory sharding only pays off for billion-parameter models that cannot fit on a single GPU.

---

## Hardware (Explorer HPC cluster)

- **CPU stages:** 28-core nodes (2×14), 64 GB RAM — `courses`/`short` partition
- **GPU stages:** 4× NVIDIA Tesla P100-PCIE-12GB, 4 CPUs, 64 GB RAM — `courses-gpu` partition

---

## Authors

**Team 1** — Jayanth Mani · Abhinav Chandrakant Gangurde
Northeastern University · CSYE7105: High Performance Parallel Machine Learning and AI · Spring 2026

## References

- Kapitanov et al., *HaGRID — HAnd Gesture Recognition Image Dataset*, IEEE/CVF WACV 2024
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016
- Li et al., *PyTorch Distributed: Accelerating Data Parallel Training*, VLDB 2020
- Zhao et al., *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel*, VLDB 2023
- Dalal & Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005
- Micikevicius et al., *Mixed Precision Training*, ICLR 2018
