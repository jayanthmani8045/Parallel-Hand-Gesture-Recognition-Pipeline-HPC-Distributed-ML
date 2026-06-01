#!/usr/bin/env python
"""
Stage 3: EDA & Parallel Feature Engineering
Originated from notebooks: 03_eda_visualization.ipynb, 04_feature_engineering_parallel.ipynb

Performs EDA (class distribution, sample grids, pixel stats, correlation).
Extracts HOG + color features in parallel with multiprocessing.
"""
import os
import glob
import time
import gc
import numpy as np
import pandas as pd
import multiprocessing as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from collections import Counter
from skimage.feature import hog
from skimage.color import rgb2gray

DATA_DIR = "/scratch/mani.j/hagrid_project/data"
OUTPUTS_DIR = "/scratch/mani.j/hagrid_project/outputs"
FIGURES_DIR = "/scratch/mani.j/hagrid_project/figures"
CLASSES = ["fist", "palm", "stop"]
CLASS_NAMES = {0: "Fist", 1: "Palm", 2: "Stop"}


def extract_features(img_array):
    """Extract HOG + color statistics from a 224x224x3 uint8 image."""
    gray = rgb2gray(img_array)
    hog_features = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                       cells_per_block=(2, 2), block_norm='L2-Hys', feature_vector=True)
    color_features = []
    for c in range(3):
        ch = img_array[:, :, c].astype(np.float32)
        color_features.extend([ch.mean(), ch.std(),
            float(((ch - ch.mean()) ** 3).mean() / (ch.std() ** 3 + 1e-7))])
    color_features.append(img_array.astype(np.float32).mean())
    return np.concatenate([hog_features, np.array(color_features, dtype=np.float64)])


def main():
    # Load data
    images = np.load(f"{OUTPUTS_DIR}/images_224.npy")
    labels = np.load(f"{OUTPUTS_DIR}/labels.npy")
    print(f"Images: {images.shape}, Labels: {labels.shape}")

    # === EDA ===
    # Class distribution
    label_counts = Counter(labels)
    fig, ax = plt.subplots(figsize=(8, 5))
    classes = [CLASS_NAMES[i] for i in sorted(label_counts.keys())]
    counts = [label_counts[i] for i in sorted(label_counts.keys())]
    bars = ax.bar(classes, counts, color=['#2196F3', '#4CAF50', '#FF9800'], width=0.5)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 300, f'{count:,}', ha='center', fontsize=12, fontweight='bold')
    ax.set_xlabel("Gesture Class"); ax.set_ylabel("Number of Images")
    ax.set_title("HaGRID Dataset — Class Distribution"); ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout(); plt.savefig(f"{FIGURES_DIR}/eda_class_distribution.png", dpi=150); plt.close()
    print("Saved eda_class_distribution.png")

    # Sample grid
    fig, axes = plt.subplots(3, 6, figsize=(18, 10))
    for row, cls_label in enumerate(sorted(CLASS_NAMES.keys())):
        indices = np.where(labels == cls_label)[0]
        samples = np.random.choice(indices, size=6, replace=False)
        for col, idx in enumerate(samples):
            axes[row, col].imshow(images[idx]); axes[row, col].axis('off')
    plt.tight_layout(); plt.savefig(f"{FIGURES_DIR}/eda_sample_grid.png", dpi=150); plt.close()
    print("Saved eda_sample_grid.png")

    # Pixel distributions
    sample_imgs = images[np.random.choice(len(images), 10000, replace=False)]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for c, (name, color) in enumerate(zip(['Red', 'Green', 'Blue'], ['red', 'green', 'blue'])):
        vals = sample_imgs[:, :, :, c].flatten()
        axes[c].hist(vals, bins=256, range=(0, 255), color=color, alpha=0.7, density=True)
        axes[c].axvline(vals.mean(), color='black', linestyle='--', label=f'Mean={vals.mean():.1f}')
        axes[c].set_title(f"{name} Channel"); axes[c].legend()
    plt.tight_layout(); plt.savefig(f"{FIGURES_DIR}/eda_pixel_distributions.png", dpi=150); plt.close()
    print("Saved eda_pixel_distributions.png")

    # === Feature Extraction ===
    print("\nSerial feature extraction...")
    t_start = time.time()
    serial_feats = [extract_features(images[i]) for i in range(len(images))]
    t_serial = time.time() - t_start
    print(f"Serial: {t_serial:.2f}s")
    del serial_feats; gc.collect()

    images_list = [images[i] for i in range(len(images))]
    worker_counts = [2, 4, 8, 14, 28]
    feat_times = {}
    for n_workers in worker_counts:
        print(f"--- {n_workers} workers ---")
        t_start = time.time()
        with mp.Pool(n_workers) as pool:
            results = pool.map(extract_features, images_list, chunksize=500)
        feat_times[n_workers] = time.time() - t_start
        print(f"  {feat_times[n_workers]:.2f}s")
        del results; gc.collect()

    records = [{"Workers": "Serial", "Wall-Clock Time (s)": round(t_serial, 2), "Speedup": 1.0, "Efficiency": 1.0}]
    for w, t in feat_times.items():
        sp = t_serial / t
        records.append({"Workers": w, "Wall-Clock Time (s)": round(t, 2), "Speedup": round(sp, 2), "Efficiency": round(sp / w, 2)})
    df = pd.DataFrame(records)
    print("\n" + df.to_string(index=False))
    df.to_csv(f"{OUTPUTS_DIR}/stage3_feature_extraction_timing.csv", index=False)

    # Save final features
    print("\nFinal extraction with 28 workers...")
    with mp.Pool(28) as pool:
        all_feats = pool.map(extract_features, images_list, chunksize=500)
    X = np.array(all_feats, dtype=np.float32)
    np.save(f"{OUTPUTS_DIR}/features_X.npy", X)
    np.save(f"{OUTPUTS_DIR}/features_y.npy", labels)
    print(f"Saved features: {X.shape}")


if __name__ == "__main__":
    main()
