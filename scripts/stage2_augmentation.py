#!/usr/bin/env python
"""
Stage 2: Parallel Data Augmentation with Python Multiprocessing
Originated from notebook: 02_augmentation_multiprocessing.ipynb

Applies image augmentation using multiprocessing.Pool.
Benchmarks serial vs parallel (2,4,8,14,28 workers).
Saves augmented images as float32 numpy arrays.
"""
import os
import time
import gc
import numpy as np
import multiprocessing as mp
from PIL import Image, ImageEnhance, ImageFilter
import pandas as pd

OUTPUTS_DIR = "/scratch/mani.j/hagrid_project/outputs"

np.random.seed(42)


def augment_single_image(img_array):
    """Apply augmentation: flip, rotate, color jitter, blur, normalize."""
    img = Image.fromarray(img_array)
    if np.random.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    angle = np.random.uniform(-15, 15)
    img = img.rotate(angle, fillcolor=(0, 0, 0))
    img = ImageEnhance.Brightness(img).enhance(np.random.uniform(0.8, 1.2))
    img = ImageEnhance.Contrast(img).enhance(np.random.uniform(0.8, 1.2))
    img = ImageEnhance.Color(img).enhance(np.random.uniform(0.8, 1.2))
    img = ImageEnhance.Sharpness(img).enhance(np.random.uniform(0.8, 1.5))
    img = img.filter(ImageFilter.GaussianBlur(radius=np.random.uniform(0.1, 1.0)))
    arr = np.array(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return (arr - mean) / std


def main():
    images = np.load(f"{OUTPUTS_DIR}/images_224.npy")
    print(f"Loaded images: {images.shape}")

    # Serial baseline
    print("Running serial baseline...")
    t_start = time.time()
    serial = [augment_single_image(images[i]) for i in range(len(images))]
    t_serial = time.time() - t_start
    print(f"Serial: {len(serial)} images in {t_serial:.2f}s")
    del serial; gc.collect()

    # Parallel benchmark
    images_list = [images[i] for i in range(len(images))]
    worker_counts = [2, 4, 8, 14, 28]
    mp_times = {}
    for n_workers in worker_counts:
        print(f"\n--- Pool with {n_workers} workers ---")
        t_start = time.time()
        with mp.Pool(processes=n_workers) as pool:
            results = pool.map(augment_single_image, images_list, chunksize=500)
        mp_times[n_workers] = time.time() - t_start
        print(f"  Workers={n_workers}: {len(results)} images in {mp_times[n_workers]:.2f}s")
        del results; gc.collect()

    # Results table
    records = [{"Workers": "Serial", "Wall-Clock Time (s)": round(t_serial, 2), "Speedup": 1.0, "Efficiency": 1.0}]
    for w, t in mp_times.items():
        sp = t_serial / t
        records.append({"Workers": w, "Wall-Clock Time (s)": round(t, 2), "Speedup": round(sp, 2), "Efficiency": round(sp / w, 2)})
    df = pd.DataFrame(records)
    print("\n" + df.to_string(index=False))
    df.to_csv(f"{OUTPUTS_DIR}/stage2_mp_timing.csv", index=False)

    # Save augmented data
    print("\nFinal augmentation with 4 workers...")
    t_start = time.time()
    with mp.Pool(processes=4) as pool:
        aug_results = pool.map(augment_single_image, images_list, chunksize=500)
    print(f"Done in {time.time() - t_start:.2f}s")
    aug_array = np.stack(aug_results)
    np.save(f"{OUTPUTS_DIR}/images_augmented.npy", aug_array)
    print(f"Saved: {aug_array.shape}")


if __name__ == "__main__":
    main()
