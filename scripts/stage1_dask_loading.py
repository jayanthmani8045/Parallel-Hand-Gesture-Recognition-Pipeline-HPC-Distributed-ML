#!/usr/bin/env python
"""
Stage 1: Parallel Data Loading & Preprocessing with Dask
Originated from notebook: 01_data_loading_dask.ipynb

Loads and resizes 94K FullHD images from HaGRID using Dask Bag.
Benchmarks serial vs parallel (2,4,8,14,28 workers).
Saves processed images as numpy arrays.
"""
import os
import glob
import time
import numpy as np
from PIL import Image
import dask.bag as db
from dask.diagnostics import ProgressBar, ResourceProfiler
import pandas as pd

DATA_DIR = "/scratch/mani.j/hagrid_project/data"
OUTPUTS_DIR = "/scratch/mani.j/hagrid_project/outputs"
FIGURES_DIR = "/scratch/mani.j/hagrid_project/figures"
CLASSES = ["fist", "palm", "stop"]
TARGET_SIZE = (224, 224)


def load_and_resize(path):
    """Load a single image, resize to 224x224, return as numpy array."""
    try:
        img = Image.open(path).convert("RGB")
        img = img.resize(TARGET_SIZE, Image.BILINEAR)
        return np.array(img, dtype=np.uint8)
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None


def main():
    # Collect all image paths
    image_paths, image_labels = [], []
    for label, cls in enumerate(CLASSES):
        paths = sorted(glob.glob(os.path.join(DATA_DIR, cls, "*.jpg")))
        image_paths.extend(paths)
        image_labels.extend([label] * len(paths))
    print(f"Total images: {len(image_paths)}")

    # Serial baseline
    print("Running serial baseline...")
    t_start = time.time()
    serial_results = [load_and_resize(p) for p in image_paths]
    serial_results = [r for r in serial_results if r is not None]
    t_serial = time.time() - t_start
    print(f"Serial: {len(serial_results)} images in {t_serial:.2f}s")
    del serial_results

    # Dask parallel benchmark
    worker_counts = [2, 4, 8, 14, 28]
    dask_times = {}
    for n_workers in worker_counts:
        print(f"\n--- Dask Bag with {n_workers} workers ---")
        bag = db.from_sequence(image_paths, npartitions=n_workers * 4)
        bag_mapped = bag.map(load_and_resize).filter(lambda x: x is not None)
        with ProgressBar():
            t_start = time.time()
            results = bag_mapped.compute(scheduler="processes", num_workers=n_workers)
            t_elapsed = time.time() - t_start
        dask_times[n_workers] = t_elapsed
        print(f"  Workers={n_workers}: {len(results)} images in {t_elapsed:.2f}s")
        del results

    # Compute speedup and efficiency
    records = [{"Workers": "Serial", "Wall-Clock Time (s)": round(t_serial, 2), "Speedup": 1.0, "Efficiency": 1.0}]
    for w, t in dask_times.items():
        sp = t_serial / t
        records.append({"Workers": w, "Wall-Clock Time (s)": round(t, 2), "Speedup": round(sp, 2), "Efficiency": round(sp / w, 2)})
    df = pd.DataFrame(records)
    print("\n" + df.to_string(index=False))
    df.to_csv(f"{OUTPUTS_DIR}/stage1_dask_timing.csv", index=False)

    # Final run to save data
    print("\nFinal run with 28 workers to save data...")
    bag = db.from_sequence(image_paths, npartitions=112)
    bag_mapped = bag.map(load_and_resize).filter(lambda x: x is not None)
    with ProgressBar():
        results_final = bag_mapped.compute(scheduler="processes", num_workers=28)
    images_array = np.stack(results_final)
    labels_array = np.array(image_labels[:len(results_final)])
    print(f"Saving: images {images_array.shape}, labels {labels_array.shape}")
    np.save(f"{OUTPUTS_DIR}/images_224.npy", images_array)
    np.save(f"{OUTPUTS_DIR}/labels.npy", labels_array)
    print("Done.")


if __name__ == "__main__":
    main()
