"""
Federated client implementation with CUDA-first execution and AMP.
"""

import sys
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import flwr as fl
from typing import Dict, Tuple, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from centralized.train_baseline import FraudDetectionModel, apply_lora, evaluate
from data.datasets import create_dataloader
from utils.device import get_device, using_cuda


class FraudDetectionClient(fl.client.NumPyClient):
    """Flower-style client used in local simulation loop."""

    def __init__(
        self,
        client_id: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        local_epochs: int = 3,
        batch_size: int = 32,
        lr: float = 0.001,
        use_lora: bool = True,
        lora_rank: int = 4,
        proximal_mu: float = 0.0,
        max_train_samples: int = 20000,
        max_batches_per_epoch: int = 30,
    ):
        self.client_id = client_id
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.proximal_mu = proximal_mu
        self.max_batches_per_epoch = max_batches_per_epoch
        self.device = get_device()
        self.use_amp = using_cuda(self.device)

        X_train, y_train = self._subsample_train_data(X_train, y_train, max_train_samples)
        self.train_loader = create_dataloader(X_train, y_train, batch_size=batch_size, shuffle=True)
        self.test_loader = create_dataloader(X_test, y_test, batch_size=batch_size, shuffle=False)

        input_dim = X_train.shape[1]
        self.model = FraudDetectionModel(input_dim=input_dim)
        if use_lora:
            self.model = apply_lora(self.model, rank=lora_rank)
        self.model = self.model.to(self.device)

        n_fraud = int(y_train.sum())
        n_legit = int(len(y_train) - n_fraud)
        fraud_weight = (n_legit / max(n_fraud, 1)) if n_fraud > 0 else 1.0
        weight = torch.tensor([1.0, fraud_weight], dtype=torch.float32, device=self.device)
        self.criterion = nn.CrossEntropyLoss(weight=weight)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.n_samples = len(y_train)

        print(
            f"  Client {client_id}: {self.n_samples} samples "
            f"(fraud ratio: {y_train.mean():.4f}) | device={self.device}"
        )

    @staticmethod
    def _subsample_train_data(X_train, y_train, max_train_samples):
        if max_train_samples is None or len(y_train) <= max_train_samples:
            return X_train, y_train
        pos_idx = np.where(y_train == 1)[0]
        neg_idx = np.where(y_train == 0)[0]
        keep_neg = max(0, max_train_samples - len(pos_idx))
        if keep_neg >= len(neg_idx):
            return X_train, y_train
        rng = np.random.default_rng(42)
        sampled_neg = rng.choice(neg_idx, size=keep_neg, replace=False)
        keep_idx = np.concatenate([pos_idx, sampled_neg])
        rng.shuffle(keep_idx)
        return X_train[keep_idx], y_train[keep_idx]

    def get_parameters(self, config=None):
        return [param.detach().cpu().numpy() for param in self.model.parameters() if param.requires_grad]

    def set_parameters(self, parameters: List[np.ndarray]):
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        for param, new_param in zip(trainable_params, parameters):
            param.data = torch.tensor(new_param, dtype=param.dtype, device=self.device)

    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple:
        self.set_parameters(parameters)

        if self.proximal_mu > 0:
            global_params = [p.clone().detach() for p in self.model.parameters() if p.requires_grad]
        else:
            global_params = None

        optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.lr)
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for _ in range(self.local_epochs):
            for batch_idx, (features, labels) in enumerate(self.train_loader):
                features = features.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    outputs = self.model(features)
                    loss = self.criterion(outputs, labels)
                    if self.proximal_mu > 0 and global_params is not None:
                        prox = 0.0
                        for local_param, global_param in zip(
                            [p for p in self.model.parameters() if p.requires_grad],
                            global_params,
                        ):
                            prox += ((local_param - global_param) ** 2).sum()
                        loss = loss + (self.proximal_mu / 2.0) * prox

                self.scaler.scale(loss).backward()
                self.scaler.step(optimizer)
                self.scaler.update()

                total_loss += float(loss.detach().cpu().item())
                n_batches += 1
                if self.max_batches_per_epoch is not None and (batch_idx + 1) >= self.max_batches_per_epoch:
                    break

        avg_loss = total_loss / max(n_batches, 1)
        return self.get_parameters(), self.n_samples, {"loss": float(avg_loss)}

    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple:
        self.set_parameters(parameters)
        threshold = float(config.get("threshold", 0.5)) if config else 0.5
        metrics = evaluate(self.model, self.test_loader, self.device, threshold=threshold, use_amp=self.use_amp)
        loss = 1.0 - metrics["accuracy"]
        return float(loss), len(self.test_loader.dataset), metrics


def create_client_fn(
    client_data: List[Tuple[np.ndarray, np.ndarray]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    local_epochs: int = 3,
    batch_size: int = 32,
    lr: float = 0.001,
    use_lora: bool = True,
    lora_rank: int = 4,
    proximal_mu: float = 0.0,
    max_train_samples: int = 20000,
    max_batches_per_epoch: int = 30,
):
    """Client factory."""

    def client_fn(cid: str) -> fl.client.NumPyClient:
        client_id = int(cid)
        X_train, y_train = client_data[client_id]
        return FraudDetectionClient(
            client_id=client_id,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            local_epochs=local_epochs,
            batch_size=batch_size,
            lr=lr,
            use_lora=use_lora,
            lora_rank=lora_rank,
            proximal_mu=proximal_mu,
            max_train_samples=max_train_samples,
            max_batches_per_epoch=max_batches_per_epoch,
        )

    return client_fn

