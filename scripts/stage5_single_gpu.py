#!/usr/bin/env python
"""
Stage 5: Single-GPU Baseline — ResNet50 FP32 vs AMP
Originated from notebook: 05_single_gpu_baseline.ipynb

Fine-tunes ResNet50 on single GPU with FP32 and AMP.
Measures wall-clock time, throughput, peak memory, accuracy.
"""
import os
import time
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import models

OUTPUTS_DIR = "/scratch/mani.j/hagrid_project/outputs"
MODELS_DIR = "/scratch/mani.j/hagrid_project/models"
DEVICE = torch.device("cuda:0")
NUM_CLASSES = 3
BATCH_SIZE = 64
NUM_EPOCHS = 5
LR = 1e-3


def create_model():
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device, use_amp=False):
    model.train()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    running_loss, correct, total = 0.0, 0, 0
    start = time.time()
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * images.size(0)
        _, pred = outputs.max(1)
        total += labels.size(0)
        correct += pred.eq(labels).sum().item()
    elapsed = time.time() - start
    return running_loss / total, correct / total, total / elapsed, elapsed


def evaluate(model, loader, criterion, device, use_amp=False):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, pred = outputs.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()
    return running_loss / total, correct / total


def run_training(mode_name, use_amp):
    print(f"\n{'='*60}\n{mode_name} TRAINING\n{'='*60}")
    model = create_model().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    torch.cuda.reset_peak_memory_stats()
    total_start = time.time()
    history = []
    for epoch in range(NUM_EPOCHS):
        loss, acc, tp, et = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE, use_amp)
        vl, va = evaluate(model, val_loader, criterion, DEVICE, use_amp)
        history.append({"Epoch": epoch+1, "Throughput": tp, "Time": et})
        print(f"Epoch {epoch+1} | Loss: {loss:.4f} | Acc: {acc:.4f} | Val Acc: {va:.4f} | {tp:.1f} img/s | {et:.1f}s")
    total_time = time.time() - total_start
    peak_mem = torch.cuda.max_memory_allocated() / 1e9
    _, test_acc = evaluate(model, test_loader, criterion, DEVICE, use_amp)
    avg_tp = np.mean([h["Throughput"] for h in history])
    print(f"Total: {total_time:.2f}s | Peak Mem: {peak_mem:.2f} GB | Test Acc: {test_acc:.4f}")
    torch.save(model.state_dict(), f"{MODELS_DIR}/resnet50_{mode_name.lower()}.pth")
    del model, optimizer; torch.cuda.empty_cache(); gc.collect()
    return total_time, avg_tp, peak_mem, test_acc


def main():
    global train_loader, val_loader, test_loader
    images = np.load(f"{OUTPUTS_DIR}/images_augmented.npy")
    labels = np.load(f"{OUTPUTS_DIR}/labels.npy")
    images_t = torch.from_numpy(images).permute(0, 3, 1, 2).float()
    labels_t = torch.from_numpy(labels).long()
    del images; gc.collect()

    dataset = TensorDataset(images_t, labels_t)
    total = len(dataset)
    train_ds, val_ds, test_ds = random_split(dataset, [int(.7*total), int(.15*total), total-int(.7*total)-int(.15*total)],
                                              generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    fp32_time, fp32_tp, fp32_mem, fp32_acc = run_training("FP32", False)
    amp_time, amp_tp, amp_mem, amp_acc = run_training("AMP", True)

    df = pd.DataFrame([
        {"Mode": "FP32", "Total Time (s)": round(fp32_time, 2), "Avg Throughput (img/s)": round(fp32_tp, 1), "Peak GPU Memory (GB)": round(fp32_mem, 2), "Test Accuracy": round(fp32_acc, 4)},
        {"Mode": "AMP", "Total Time (s)": round(amp_time, 2), "Avg Throughput (img/s)": round(amp_tp, 1), "Peak GPU Memory (GB)": round(amp_mem, 2), "Test Accuracy": round(amp_acc, 4)},
    ])
    print("\n" + df.to_string(index=False))
    df.to_csv(f"{OUTPUTS_DIR}/stage5_fp32_vs_amp.csv", index=False)
    print(f"AMP Speedup: {fp32_time/amp_time:.2f}x | Memory Saved: {(1-amp_mem/fp32_mem)*100:.1f}%")


if __name__ == "__main__":
    main()
