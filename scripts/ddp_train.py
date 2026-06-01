#!/usr/bin/env python
"""
Stage 6: DDP Training Script for ResNet50 on HaGRID
Originated from notebook: 06_ddp_training.ipynb
Launch with: torchrun --nproc_per_node=N ddp_train.py --epochs 5
"""
import os
import time
import gc
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.utils.data.distributed import DistributedSampler
from torchvision import models


def setup(rank, world_size):
    """Initialize distributed process group."""
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    """Destroy distributed process group."""
    dist.destroy_process_group()


def create_model(num_classes=3):
    """Create ResNet50 with pretrained weights, modified for 3-class classification."""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_data(data_dir, train_fraction=1.0):
    """Load augmented images and labels, create train/val/test splits."""
    images = np.load(os.path.join(data_dir, "images_augmented.npy"))
    labels = np.load(os.path.join(data_dir, "labels.npy"))
    
    images_tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float()
    labels_tensor = torch.from_numpy(labels).long()
    del images
    gc.collect()
    
    dataset = TensorDataset(images_tensor, labels_tensor)
    
    total = len(dataset)
    train_size = int(0.7 * total)
    val_size = int(0.15 * total)
    test_size = total - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # For weak scaling: use only a fraction of training data
    if train_fraction < 1.0:
        subset_size = int(len(train_dataset) * train_fraction)
        train_dataset, _ = random_split(
            train_dataset, [subset_size, len(train_dataset) - subset_size],
            generator=torch.Generator().manual_seed(42)
        )
    
    return train_dataset, val_dataset, test_dataset


def train_one_epoch(model, dataloader, criterion, optimizer, device, sampler, epoch):
    """Train for one epoch with DDP."""
    model.train()
    sampler.set_epoch(epoch)
    
    running_loss = 0.0
    correct = 0
    total = 0
    start_time = time.time()
    
    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    elapsed = time.time() - start_time
    
    # Gather metrics across all ranks
    metrics = torch.tensor([running_loss, correct, total, elapsed], device=device)
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    
    avg_loss = metrics[0].item() / metrics[2].item()
    accuracy = metrics[1].item() / metrics[2].item()
    # Use max time across ranks for wall-clock
    time_tensor = torch.tensor([elapsed], device=device)
    dist.all_reduce(time_tensor, op=dist.ReduceOp.MAX)
    wall_time = time_tensor.item()
    throughput = metrics[2].item() / wall_time
    
    return avg_loss, accuracy, throughput, wall_time


def evaluate(model, dataloader, criterion, device):
    """Evaluate model across distributed processes."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    metrics = torch.tensor([running_loss, correct, total], device=device)
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    
    return metrics[0].item() / metrics[2].item(), metrics[1].item() / metrics[2].item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data_dir", type=str, default="/scratch/mani.j/hagrid_project/outputs")
    parser.add_argument("--output_dir", type=str, default="/scratch/mani.j/hagrid_project/outputs")
    parser.add_argument("--model_dir", type=str, default="/scratch/mani.j/hagrid_project/models")
    parser.add_argument("--train_fraction", type=float, default=1.0, help="Fraction of training data (for weak scaling)")
    args = parser.parse_args()
    
    # DDP setup — rank and world_size from torchrun environment variables
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    setup(rank, world_size)
    
    if rank == 0:
        print(f"DDP Training: {world_size} GPU(s), batch_size={args.batch_size}, "
              f"train_fraction={args.train_fraction}")
        print(f"GPU: {torch.cuda.get_device_name(rank)}")
    
    # Load data
    train_dataset, val_dataset, test_dataset = load_data(args.data_dir, args.train_fraction)
    
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    test_sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, sampler=val_sampler,
                            num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, sampler=test_sampler,
                             num_workers=2, pin_memory=True)
    
    # Create model and wrap with DDP
    model = create_model().to(rank)
    model = DDP(model, device_ids=[rank])
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Training loop
    torch.cuda.reset_peak_memory_stats(rank)
    total_start = time.time()
    history = []
    
    for epoch in range(args.epochs):
        train_loss, train_acc, throughput, epoch_time = train_one_epoch(
            model, train_loader, criterion, optimizer, rank, train_sampler, epoch
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, rank)
        
        if rank == 0:
            history.append({
                "Epoch": epoch + 1,
                "Train Loss": round(train_loss, 4),
                "Train Acc": round(train_acc, 4),
                "Val Loss": round(val_loss, 4),
                "Val Acc": round(val_acc, 4),
                "Throughput (img/s)": round(throughput, 1),
                "Epoch Time (s)": round(epoch_time, 1),
            })
            print(f"Epoch {epoch+1}/{args.epochs} | "
                  f"Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | "
                  f"Val Acc: {val_acc:.4f} | "
                  f"Throughput: {throughput:.1f} img/s | Time: {epoch_time:.1f}s")
    
    total_time = time.time() - total_start
    peak_mem = torch.cuda.max_memory_allocated(rank) / 1e9
    
    # Test evaluation
    test_loss, test_acc = evaluate(model, test_loader, criterion, rank)
    
    if rank == 0:
        print(f"\nTotal Training Time: {total_time:.2f}s")
        print(f"Peak GPU Memory (per GPU): {peak_mem:.2f} GB")
        print(f"Test Accuracy: {test_acc:.4f}")
        
        # Save results
        import pandas as pd
        tag = f"ddp_{world_size}gpu"
        if args.train_fraction < 1.0:
            tag += f"_frac{args.train_fraction}"
        
        results = {
            "Method": f"DDP-{world_size}GPU",
            "GPUs": world_size,
            "Total Time (s)": round(total_time, 2),
            "Avg Throughput (img/s)": round(np.mean([h["Throughput (img/s)"] for h in history]), 1),
            "Peak Mem/GPU (GB)": round(peak_mem, 2),
            "Test Accuracy": round(test_acc, 4),
            "Train Fraction": args.train_fraction,
        }
        
        # Save to file
        import json
        results_file = os.path.join(args.output_dir, f"stage6_{tag}.json")
        with open(results_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {results_file}")
        
        # Save model
        torch.save(model.module.state_dict(), os.path.join(args.model_dir, f"resnet50_{tag}.pth"))
    
    cleanup()


if __name__ == "__main__":
    main()
