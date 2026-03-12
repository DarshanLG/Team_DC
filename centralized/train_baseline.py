"""
Centralized baseline training with LoRA, threshold tuning, and PR-AUC reporting.
"""

import sys
import os
import argparse
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.datasets import load_fraud_data, create_dataloader
from utils.device import get_device, using_cuda


class FraudDetectionModel(nn.Module):
    """Small MLP fraud detector."""

    def __init__(self, input_dim=30, hidden_dims=None, num_classes=2, dropout=0.3):
        super().__init__()
        hidden_dims = hidden_dims or [128, 64, 32]
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

    def get_parameters(self):
        return [param.cpu().detach().numpy() for param in self.parameters()]

    def set_parameters(self, parameters):
        for param, new_param in zip(self.parameters(), parameters):
            param.data = torch.tensor(new_param, dtype=param.dtype, device=param.device)


class LoRALinear(nn.Module):
    """LoRA wrapper for linear layers."""

    def __init__(self, original_layer, rank=4, alpha=1.0):
        super().__init__()
        self.original_layer = original_layer
        self.rank = rank
        self.alpha = alpha

        d_in = original_layer.in_features
        d_out = original_layer.out_features
        for param in self.original_layer.parameters():
            param.requires_grad = False
        self.lora_A = nn.Parameter(torch.randn(d_in, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, d_out))

    def forward(self, x):
        original_output = self.original_layer(x)
        lora_output = (x @ self.lora_A @ self.lora_B) * self.alpha
        return original_output + lora_output

    @property
    def trainable_params(self):
        return self.lora_A.numel() + self.lora_B.numel()

    @property
    def original_params(self):
        return sum(p.numel() for p in self.original_layer.parameters())


def apply_lora(model, rank=4, alpha=1.0):
    """Apply LoRA adapters to all linear layers."""
    for _, module in model.named_modules():
        if isinstance(module, nn.Sequential):
            for i, layer in enumerate(module):
                if isinstance(layer, nn.Linear):
                    module[i] = LoRALinear(layer, rank=rank, alpha=alpha)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\nLoRA Applied (rank={rank}):")
    print(f"  Total parameters:     {total:,}")
    print(f"  Trainable parameters: {trainable:,}")
    print(f"  Reduction:            {(1 - trainable/total)*100:.1f}%")
    print(f"  Communication saving: ~{total/trainable:.1f}x smaller updates\n")
    return model


def train_one_epoch(model, dataloader, criterion, optimizer, device, scaler, use_amp):
    """Train one epoch with optional AMP."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for features, labels in dataloader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(features)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach().cpu().item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


def collect_probabilities(model, dataloader, device, use_amp=False):
    """Collect labels and positive probabilities for threshold tuning/metrics."""
    model.eval()
    all_labels, all_probs = [], []
    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(features)
                probs = torch.softmax(outputs, dim=1)[:, 1]
            all_labels.extend(labels.detach().cpu().numpy())
            all_probs.extend(probs.detach().float().cpu().numpy())
    return np.array(all_labels), np.array(all_probs)


def compute_metrics_at_threshold(all_labels, all_probs, threshold):
    """Compute metrics at a fixed threshold."""
    all_preds = (all_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1_score": f1_score(all_labels, all_preds, zero_division=0),
        "auc_roc": roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0,
        "pr_auc": average_precision_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def tune_threshold(all_labels, all_probs):
    """Sweep thresholds 0.01..0.99, maximizing F1."""
    best_metrics = None
    for threshold in np.arange(0.01, 1.0, 0.01):
        metrics = compute_metrics_at_threshold(all_labels, all_probs, threshold)
        if (
            best_metrics is None
            or metrics["f1_score"] > best_metrics["f1_score"]
            or (metrics["f1_score"] == best_metrics["f1_score"] and metrics["recall"] > best_metrics["recall"])
        ):
            best_metrics = metrics
    return best_metrics


def evaluate(model, dataloader, device, threshold=0.5, use_amp=False):
    """Evaluate model at a chosen threshold."""
    all_labels, all_probs = collect_probabilities(model, dataloader, device, use_amp=use_amp)
    return compute_metrics_at_threshold(all_labels, all_probs, threshold)


def main():
    parser = argparse.ArgumentParser(description="Centralized Fraud Detection Training")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_rank", type=int, default=4)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    device = get_device()
    use_amp = using_cuda(device)
    print(f"Using device: {device}")
    if use_amp:
        print(f"CUDA GPU: {torch.cuda.get_device_name(0)}")
    os.makedirs(args.output_dir, exist_ok=True)

    X_train_full, X_test, y_train_full, y_test = load_fraud_data(args.data_path)
    threshold_tuning_source = "validation"
    try:
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full,
            y_train_full,
            test_size=0.1,
            random_state=42,
            stratify=y_train_full,
        )
        val_loader = create_dataloader(X_val, y_val, args.batch_size, shuffle=False)
    except ValueError:
        X_train, y_train = X_train_full, y_train_full
        X_val, y_val = X_test, y_test
        val_loader = create_dataloader(X_val, y_val, args.batch_size, shuffle=False)
        threshold_tuning_source = "test_fallback"
        print("WARNING: Validation split failed; using test split for threshold tuning.")

    train_loader = create_dataloader(X_train, y_train, args.batch_size, shuffle=True)
    test_loader = create_dataloader(X_test, y_test, args.batch_size, shuffle=False)

    model = FraudDetectionModel(input_dim=X_train.shape[1])
    if args.use_lora:
        model = apply_lora(model, rank=args.lora_rank)
    model = model.to(device)

    n_fraud = int(y_train.sum())
    n_legit = int(len(y_train) - n_fraud)
    fraud_weight = (n_legit / max(n_fraud, 1)) if n_fraud > 0 else 1.0
    weight = torch.tensor([1.0, fraud_weight], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    print(f"\n{'='*60}")
    print(f"  CENTRALIZED TRAINING {'(with LoRA)' if args.use_lora else '(standard)'}")
    print(f"  Epochs: {args.epochs} | Batch Size: {args.batch_size} | LR: {args.lr}")
    print(f"{'='*60}\n")

    history = {"train_loss": [], "test_metrics": [], "best_threshold": []}
    start_time = time.time()
    for epoch in range(args.epochs):
        epoch_start = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler, use_amp)
        val_labels, val_probs = collect_probabilities(model, val_loader, device, use_amp=use_amp)
        tuned_metrics = tune_threshold(val_labels, val_probs)
        metrics = evaluate(model, test_loader, device, threshold=tuned_metrics["threshold"], use_amp=use_amp)
        epoch_time = time.time() - epoch_start

        history["train_loss"].append(train_loss)
        history["test_metrics"].append(metrics)
        history["best_threshold"].append(tuned_metrics["threshold"])

        print(
            f"  Epoch {epoch+1:3d}/{args.epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Acc: {metrics['accuracy']:.4f} | "
            f"F1: {metrics['f1_score']:.4f} | "
            f"Rec: {metrics['recall']:.4f} | "
            f"PR-AUC: {metrics['pr_auc']:.4f} | "
            f"Thr: {metrics['threshold']:.2f} | "
            f"AUC: {metrics['auc_roc']:.4f} | "
            f"Time: {epoch_time:.2f}s"
        )

    total_time = time.time() - start_time
    final_metrics = history["test_metrics"][-1]

    print(f"\n{'='*60}")
    print("  CENTRALIZED TRAINING COMPLETE")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Final Accuracy:  {final_metrics['accuracy']:.4f}")
    print(f"  Final Precision: {final_metrics['precision']:.4f}")
    print(f"  Final Recall:    {final_metrics['recall']:.4f}")
    print(f"  Final F1 Score:  {final_metrics['f1_score']:.4f}")
    print(f"  Final PR-AUC:    {final_metrics['pr_auc']:.4f}")
    print(f"  Final AUC-ROC:   {final_metrics['auc_roc']:.4f}")
    print(f"  Best Threshold:  {final_metrics['threshold']:.2f}")
    print(f"  Confusion Matrix: {final_metrics['confusion_matrix']}")
    print(f"{'='*60}\n")

    results = {
        "type": "centralized",
        "use_lora": args.use_lora,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "device": str(device),
        "amp_enabled": use_amp,
        "threshold_tuning_source": threshold_tuning_source,
        "total_time": total_time,
        "best_threshold": final_metrics["threshold"],
        "final_metrics": final_metrics,
        "history": {
            "train_loss": history["train_loss"],
            "accuracy": [m["accuracy"] for m in history["test_metrics"]],
            "f1_score": [m["f1_score"] for m in history["test_metrics"]],
            "recall": [m["recall"] for m in history["test_metrics"]],
            "precision": [m["precision"] for m in history["test_metrics"]],
            "pr_auc": [m["pr_auc"] for m in history["test_metrics"]],
            "auc_roc": [m["auc_roc"] for m in history["test_metrics"]],
            "threshold": history["best_threshold"],
        },
    }

    output_path = os.path.join(args.output_dir, "centralized_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")
    return results


if __name__ == "__main__":
    main()
