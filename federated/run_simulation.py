"""
run_simulation.py - Federated learning runner without Ray dependency.
"""

import sys
import os
import argparse
import json
import time
import numpy as np
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.datasets import load_fraud_data, create_dataloader
from data.partition import (
    partition_data_dirichlet,
    partition_data_iid,
    print_partition_summary,
    get_partition_statistics,
)
from federated.client import create_client_fn
from centralized.train_baseline import (
    FraudDetectionModel,
    apply_lora,
    collect_probabilities,
    tune_threshold,
    evaluate,
)
from utils.device import get_device, using_cuda


def aggregate_weighted(client_updates):
    """Weighted average of client parameter lists."""
    total_samples = sum(n for _, n in client_updates)
    n_params = len(client_updates[0][0])
    agg = []
    for p_idx in range(n_params):
        weighted = sum(params[p_idx] * n for params, n in client_updates) / total_samples
        agg.append(weighted)
    return agg


def evaluate_global(global_params, input_dim, use_lora, lora_rank, val_loader, test_loader):
    device = get_device()
    use_amp = using_cuda(device)
    model = FraudDetectionModel(input_dim=input_dim)
    if use_lora:
        model = apply_lora(model, rank=lora_rank)
    model = model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    for param, new_param in zip(trainable_params, global_params):
        param.data = torch.tensor(new_param, dtype=param.dtype, device=device)

    val_labels, val_probs = collect_probabilities(model, val_loader, device, use_amp=use_amp)
    tuned = tune_threshold(val_labels, val_probs)
    test_metrics = evaluate(model, test_loader, device, threshold=tuned["threshold"], use_amp=use_amp)
    test_metrics["threshold_tuning_source"] = "validation"
    test_metrics["validation_metrics_at_best_threshold"] = {
        "f1_score": tuned["f1_score"],
        "precision": tuned["precision"],
        "recall": tuned["recall"],
        "auc_roc": tuned["auc_roc"],
        "pr_auc": tuned["pr_auc"],
        "confusion_matrix": tuned["confusion_matrix"],
    }
    return test_metrics


def run_federated_simulation(
    strategy: str = "fedavg",
    num_clients: int = 5,
    num_rounds: int = 20,
    alpha: float = 0.5,
    local_epochs: int = 3,
    batch_size: int = 32,
    lr: float = 0.001,
    use_lora: bool = True,
    lora_rank: int = 4,
    proximal_mu: float = 0.1,
    iid: bool = False,
    min_pos_per_client: int = 10,
    max_train_samples: int = 20000,
    max_batches_per_epoch: int = 30,
    data_path: str = None,
    output_dir: str = "results",
):
    os.makedirs(output_dir, exist_ok=True)
    device = get_device()
    use_amp = using_cuda(device)

    print(f"\n{'='*60}")
    print(f"  FEDERATED LEARNING SIMULATION")
    print(f"  Device:       {device}")
    if use_amp:
        print(f"  CUDA GPU:     {torch.cuda.get_device_name(0)}")
        print(f"  MixedPrecision: enabled")
    else:
        print(f"  MixedPrecision: disabled")
    print(f"  Strategy:     {strategy.upper()}")
    print(f"  Clients:      {num_clients}")
    print(f"  Rounds:       {num_rounds}")
    print(f"  Data split:   {'IID' if iid else f'Non-IID (Dirichlet alpha={alpha})'}")
    print(f"  LoRA:         {'Yes (rank=' + str(lora_rank) + ')' if use_lora else 'No'}")
    if strategy.lower() == "fedprox":
        print(f"  Proximal mu:  {proximal_mu}")
    print(f"{'='*60}")

    X_train_full, X_test, y_train_full, y_test = load_fraud_data(data_path)
    input_dim = X_train_full.shape[1]

    threshold_tuning_source = "validation"
    try:
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full,
            y_train_full,
            test_size=0.1,
            random_state=42,
            stratify=y_train_full,
        )
    except ValueError:
        X_train, y_train = X_train_full, y_train_full
        X_val, y_val = X_test, y_test
        threshold_tuning_source = "test_fallback"
        print("WARNING: Validation split failed; using test split for threshold tuning.")

    if iid:
        client_data = partition_data_iid(X_train, y_train, num_clients)
    else:
        client_data = partition_data_dirichlet(
            X_train,
            y_train,
            num_clients,
            alpha,
            min_pos_per_client=min_pos_per_client,
        )
    print_partition_summary(client_data, alpha=None if iid else alpha)
    partition_stats = get_partition_statistics(client_data)
    client_class_counts = [
        {
            "client_id": c["client_id"],
            "n_fraud": c["n_fraud"],
            "n_legit": c["n_legit"],
            "n_samples": c["n_samples"],
        }
        for c in partition_stats["clients"]
    ]

    temp_model = FraudDetectionModel(input_dim=input_dim)
    if use_lora:
        temp_model = apply_lora(temp_model, rank=lora_rank)
    temp_model = temp_model.to(device)
    trainable_params = [p for p in temp_model.parameters() if p.requires_grad]
    global_parameters = [p.detach().cpu().numpy().copy() for p in trainable_params]
    trainable_count = sum(p.numel() for p in trainable_params)
    bytes_per_round = trainable_count * 4 * num_clients * 2
    del temp_model

    print(f"  Communication per round: {bytes_per_round / 1024:.1f} KB")
    print(f"  Total communication ({num_rounds} rounds): {bytes_per_round * num_rounds / 1024 / 1024:.2f} MB")

    client_fn = create_client_fn(
        client_data=client_data,
        X_test=X_test,
        y_test=y_test,
        local_epochs=local_epochs,
        batch_size=batch_size,
        lr=lr,
        use_lora=use_lora,
        lora_rank=lora_rank,
        proximal_mu=proximal_mu if strategy.lower() == "fedprox" else 0.0,
        max_train_samples=max_train_samples,
        max_batches_per_epoch=max_batches_per_epoch,
    )
    clients = [client_fn(str(i)) for i in range(num_clients)]

    val_loader = create_dataloader(X_val, y_val, batch_size=batch_size, shuffle=False)
    test_loader = create_dataloader(X_test, y_test, batch_size=batch_size, shuffle=False)

    start_time = time.time()
    metrics_history = {}
    losses = []

    for rnd in range(1, num_rounds + 1):
        updates = []
        for client in clients:
            params, n_samples, _ = client.fit(global_parameters, config={})
            updates.append((params, n_samples))
        global_parameters = aggregate_weighted(updates)

        metrics = evaluate_global(global_parameters, input_dim, use_lora, lora_rank, val_loader, test_loader)
        for k, v in metrics.items():
            metrics_history.setdefault(k, []).append((rnd, float(v) if isinstance(v, (int, float, np.floating)) else v))
        losses.append((rnd, 1.0 - metrics["accuracy"]))
        print(
            f"  Round {rnd:3d}/{num_rounds} | "
            f"Acc: {metrics['accuracy']:.4f} | "
            f"F1: {metrics['f1_score']:.4f} | "
            f"Rec: {metrics['recall']:.4f} | "
            f"PR-AUC: {metrics['pr_auc']:.4f} | "
            f"Thr: {metrics['threshold']:.2f}"
        )

    total_time = time.time() - start_time
    final_metrics = {k: v[-1][1] for k, v in metrics_history.items() if v}

    results = {
        "type": "federated",
        "strategy": strategy,
        "num_clients": num_clients,
        "num_rounds": num_rounds,
        "alpha": alpha if not iid else "iid",
        "threshold_tuning_source": threshold_tuning_source,
        "min_pos_per_client": min_pos_per_client,
        "max_train_samples": max_train_samples,
        "max_batches_per_epoch": max_batches_per_epoch,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "device": str(device),
        "amp_enabled": use_amp,
        "use_lora": use_lora,
        "lora_rank": lora_rank,
        "proximal_mu": proximal_mu if strategy.lower() == "fedprox" else 0.0,
        "total_time": total_time,
        "bytes_per_round": bytes_per_round,
        "total_communication_bytes": bytes_per_round * num_rounds,
        "client_class_counts": client_class_counts,
        "losses": losses,
        "metrics": metrics_history,
        "final_metrics": final_metrics,
        "best_threshold": final_metrics.get("threshold"),
    }

    prox_part = f"_mu{proximal_mu}" if strategy.lower() == "fedprox" else ""
    filename = f"federated_{strategy}_{num_clients}clients_alpha{alpha}_rounds{num_rounds}{prox_part}.json"
    output_path = os.path.join(output_dir, filename)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"  SIMULATION COMPLETE")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Results saved to: {output_path}")
    print(f"{'='*60}\n")

    return results


def main():
    parser = argparse.ArgumentParser(description="Federated Fraud Detection Simulation")
    parser.add_argument("--strategy", type=str, default="fedavg", choices=["fedavg", "fedprox"])
    parser.add_argument("--num_clients", type=int, default=5)
    parser.add_argument("--num_rounds", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--local_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--use_lora", action="store_true", default=True)
    parser.add_argument("--lora_rank", type=int, default=4)
    parser.add_argument("--proximal_mu", type=float, default=0.1)
    parser.add_argument("--iid", action="store_true")
    parser.add_argument("--min_pos_per_client", type=int, default=10)
    parser.add_argument("--max_train_samples", type=int, default=20000)
    parser.add_argument("--max_batches_per_epoch", type=int, default=30)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()
    run_federated_simulation(**vars(args))


if __name__ == "__main__":
    main()
