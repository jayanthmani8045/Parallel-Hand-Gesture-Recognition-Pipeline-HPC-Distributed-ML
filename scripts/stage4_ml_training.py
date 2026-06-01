#!/usr/bin/env python
"""
Stage 4: CPU-Based Parallel ML Training (Random Forest & XGBoost)
Originated from notebook: 04_feature_engineering_parallel.ipynb

Trains RF and XGBoost on HOG+color features with varying n_jobs.
Compares Joblib backends. Reports accuracy and confusion matrices.
"""
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from joblib import parallel_backend
import joblib as jl
import xgboost as xgb

OUTPUTS_DIR = "/scratch/mani.j/hagrid_project/outputs"
FIGURES_DIR = "/scratch/mani.j/hagrid_project/figures"
MODELS_DIR = "/scratch/mani.j/hagrid_project/models"
CLASS_NAMES = ["Fist", "Palm", "Stop"]


def main():
    X = np.load(f"{OUTPUTS_DIR}/features_X.npy")
    y = np.load(f"{OUTPUTS_DIR}/features_y.npy")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}, Features: {X_train.shape[1]}")

    n_jobs_list = [1, 2, 4, 8, 14, 28]

    # === Random Forest ===
    rf_times = {}
    rf_accuracy = None
    for nj in n_jobs_list:
        rf = RandomForestClassifier(n_estimators=200, max_depth=30, random_state=42, n_jobs=nj)
        t_start = time.time()
        rf.fit(X_train, y_train)
        rf_times[nj] = time.time() - t_start
        if rf_accuracy is None:
            rf_accuracy = accuracy_score(y_test, rf.predict(X_test))
        print(f"RF n_jobs={nj}: {rf_times[nj]:.2f}s")
    print(f"RF Accuracy: {rf_accuracy:.4f}")

    # RF confusion matrix
    y_pred_rf = rf.predict(X_test)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_title(f"Random Forest (Acc={rf_accuracy:.4f})")
    plt.tight_layout(); plt.savefig(f"{FIGURES_DIR}/stage4_rf_confusion_matrix.png", dpi=150); plt.close()

    # === XGBoost ===
    xgb_times = {}
    xgb_accuracy = None
    for nj in n_jobs_list:
        xgb_clf = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
            objective='multi:softmax', num_class=3, tree_method='hist', nthread=nj, random_state=42, verbosity=0)
        t_start = time.time()
        xgb_clf.fit(X_train, y_train)
        xgb_times[nj] = time.time() - t_start
        if xgb_accuracy is None:
            xgb_accuracy = accuracy_score(y_test, xgb_clf.predict(X_test))
        print(f"XGB n_jobs={nj}: {xgb_times[nj]:.2f}s")
    print(f"XGB Accuracy: {xgb_accuracy:.4f}")

    # XGB confusion matrix
    y_pred_xgb = xgb_clf.predict(X_test)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(confusion_matrix(y_test, y_pred_xgb), annot=True, fmt='d', cmap='Greens',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_title(f"XGBoost (Acc={xgb_accuracy:.4f})")
    plt.tight_layout(); plt.savefig(f"{FIGURES_DIR}/stage4_xgb_confusion_matrix.png", dpi=150); plt.close()

    # === Backend comparison ===
    backends = ['loky', 'threading', 'multiprocessing']
    backend_times = {}
    for backend in backends:
        rf_b = RandomForestClassifier(n_estimators=200, max_depth=30, random_state=42, n_jobs=14)
        t_start = time.time()
        with parallel_backend(backend):
            rf_b.fit(X_train, y_train)
        backend_times[backend] = time.time() - t_start
        print(f"Backend {backend}: {backend_times[backend]:.2f}s")

    # Save results
    T1_rf = rf_times[1]
    rf_records = [{"n_jobs": nj, "Time (s)": round(t, 2), "Speedup": round(T1_rf / t, 2), "Efficiency": round(T1_rf / t / nj, 2)} for nj, t in rf_times.items()]
    pd.DataFrame(rf_records).to_csv(f"{OUTPUTS_DIR}/stage4_rf_timing.csv", index=False)

    T1_xgb = xgb_times[1]
    xgb_records = [{"n_jobs": nj, "Time (s)": round(t, 2), "Speedup": round(T1_xgb / t, 2), "Efficiency": round(T1_xgb / t / nj, 2)} for nj, t in xgb_times.items()]
    pd.DataFrame(xgb_records).to_csv(f"{OUTPUTS_DIR}/stage4_xgb_timing.csv", index=False)

    # Save models
    jl.dump(rf, f"{MODELS_DIR}/random_forest_best.joblib")
    jl.dump(xgb_clf, f"{MODELS_DIR}/xgboost_best.joblib")
    jl.dump(scaler, f"{MODELS_DIR}/feature_scaler.joblib")
    print("All results and models saved.")


if __name__ == "__main__":
    main()
