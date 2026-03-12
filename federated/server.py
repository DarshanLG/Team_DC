"""
server.py - Federated Learning Server (Flower)
================================================
Implements the central aggregation server for federated fraud detection.

The server:
1. Initializes the global model
2. Broadcasts model parameters to selected clients each round
3. Collects updated parameters from clients after local training
4. Aggregates updates using FedAvg or FedProx strategy
5. Evaluates the aggregated model

Supports configurable:
- Number of communication rounds
- Fraction of clients participating per round
- Minimum number of available/fit clients
"""

import sys
import os
import json
import time
import numpy as np
import torch
import flwr as fl
from flwr.server.strategy import FedAvg, FedProx
from typing import Dict, Optional, Tuple, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from centralized.train_baseline import (
    FraudDetectionModel,
    apply_lora,
    evaluate,
    collect_probabilities,
    tune_threshold,
)
from data.datasets import create_dataloader


class FederatedServer:
    """
    Wrapper for Flower server configuration.
    
    Handles strategy selection (FedAvg vs FedProx), server-side evaluation,
    and metrics collection across communication rounds.
    """

    def __init__(
        self,
        strategy_name: str = "fedavg",
        num_rounds: int = 20,
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 1.0,
        min_fit_clients: int = 2,
        min_evaluate_clients: int = 2,
        min_available_clients: int = 2,
        proximal_mu: float = 0.1,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        X_test: np.ndarray = None,
        y_test: np.ndarray = None,
        input_dim: int = 30,
        use_lora: bool = True,
        lora_rank: int = 4,
    ):
        self.strategy_name = strategy_name
        self.num_rounds = num_rounds
        self.input_dim = input_dim
        self.use_lora = use_lora
        self.lora_rank = lora_rank

        # Create initial model for parameter initialization
        model = FraudDetectionModel(input_dim=input_dim)
        if use_lora:
            model = apply_lora(model, rank=lora_rank)

        # Get initial parameters (only trainable ones if using LoRA)
        initial_parameters = fl.common.ndarrays_to_parameters(
            [p.cpu().detach().numpy() for p in model.parameters() if p.requires_grad]
        )

        # Server-side evaluation function
        eval_fn = None
        if X_val is not None and y_val is not None and X_test is not None and y_test is not None:
            eval_fn = self._create_evaluate_fn(X_val, y_val, X_test, y_test)

        # Select strategy
        strategy_params = dict(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            initial_parameters=initial_parameters,
            evaluate_fn=eval_fn,
        )

        if strategy_name.lower() == "fedprox":
            self.strategy = FedProx(
                proximal_mu=proximal_mu,
                **strategy_params
            )
            print(f"\n  Strategy: FedProx (mu={proximal_mu})")
        else:
            self.strategy = FedAvg(**strategy_params)
            print(f"\n  Strategy: FedAvg")

    def _create_evaluate_fn(self, X_val, y_val, X_test, y_test):
        """Create server-side evaluation function."""
        val_loader = create_dataloader(X_val, y_val, batch_size=32, shuffle=False)
        test_loader = create_dataloader(X_test, y_test, batch_size=32, shuffle=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        def evaluate_fn(server_round, parameters, config):
            model = FraudDetectionModel(input_dim=self.input_dim).to(device)
            if self.use_lora:
                model = apply_lora(model, rank=self.lora_rank)

            # Set parameters
            # In Flower 1.7+, evaluate_fn receives NDArrays (list) directly
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            param_arrays = parameters if isinstance(parameters, list) else fl.common.parameters_to_ndarrays(parameters)
            for param, new_param in zip(trainable_params, param_arrays):
                param.data = torch.tensor(new_param, dtype=param.dtype, device=device)

            val_labels, val_probs = collect_probabilities(model, val_loader, device)
            tuned_metrics = tune_threshold(val_labels, val_probs)
            metrics = evaluate(model, test_loader, device, threshold=tuned_metrics["threshold"])
            metrics["threshold_tuning_source"] = "validation"
            metrics["validation_metrics_at_best_threshold"] = {
                "f1_score": tuned_metrics["f1_score"],
                "precision": tuned_metrics["precision"],
                "recall": tuned_metrics["recall"],
                "auc_roc": tuned_metrics["auc_roc"],
                "pr_auc": tuned_metrics["pr_auc"],
                "confusion_matrix": tuned_metrics["confusion_matrix"],
            }
            loss = 1.0 - metrics["accuracy"]

            print(f"  Round {server_round:3d} | "
                  f"Acc: {metrics['accuracy']:.4f} | "
                  f"F1: {metrics['f1_score']:.4f} | "
                  f"Rec: {metrics['recall']:.4f} | "
                  f"PR-AUC: {metrics['pr_auc']:.4f} | "
                  f"Thr: {metrics['threshold']:.2f} | "
                  f"AUC: {metrics['auc_roc']:.4f}")

            return float(loss), metrics

        return evaluate_fn

    def get_config(self):
        """Return Flower server configuration."""
        return fl.server.ServerConfig(num_rounds=self.num_rounds)
