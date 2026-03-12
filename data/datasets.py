"""
datasets.py - Dataset Loading Utilities for Fraud Detection
============================================================
Loads and preprocesses the Credit Card Fraud Detection dataset
for both centralized and federated training scenarios.

The dataset contains credit card transactions with features V1-V28
(PCA-transformed), Amount, Time, and a binary Class label (0=legit, 1=fraud).
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader


class FraudDataset(Dataset):
    """PyTorch Dataset for credit card fraud detection."""

    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def load_fraud_data(data_path=None, test_size=0.2, random_state=42):
    """
    Load and preprocess the Credit Card Fraud Detection dataset.
    
    If the dataset is not found locally, generates a synthetic version
    with similar statistical properties for development/testing.
    
    Args:
        data_path: Path to creditcard.csv (optional)
        test_size: Fraction of data for testing
        random_state: Random seed for reproducibility
    
    Returns:
        X_train, X_test, y_train, y_test: Preprocessed numpy arrays
    """
    if data_path and os.path.exists(data_path):
        print(f"Loading dataset from {data_path}...")
        df = pd.read_csv(data_path)
        X = df.drop(columns=["Class"]).values
        y = df["Class"].values
    else:
        print("Generating synthetic fraud detection dataset...")
        X, y = _generate_synthetic_data(
            n_samples=10000,
            n_features=30,
            fraud_ratio=0.02,
            random_state=random_state
        )

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split with stratification to maintain fraud ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print(f"Dataset loaded: {len(X_train)} train, {len(X_test)} test")
    print(f"Fraud ratio: {y.mean():.4f} ({y.sum()} fraud / {len(y)} total)")

    return X_train, X_test, y_train, y_test


def _generate_synthetic_data(n_samples=10000, n_features=30, fraud_ratio=0.02, random_state=42):
    """
    Generate synthetic fraud detection data with realistic properties.
    
    Simulates the statistical structure of real credit card data:
    - Legitimate transactions follow a multivariate normal distribution
    - Fraudulent transactions have shifted means and different covariance
    - Class imbalance mirrors real-world fraud rates (~2%)
    """
    np.random.seed(random_state)

    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    # Generate legitimate transactions (majority class)
    X_legit = np.random.randn(n_legit, n_features) * 1.0

    # Generate fraudulent transactions (shifted distribution)
    # Fraud patterns differ in specific feature dimensions
    X_fraud = np.random.randn(n_fraud, n_features) * 1.5
    X_fraud[:, :5] += np.random.uniform(2.0, 4.0, size=(n_fraud, 5))  # Key fraud indicators
    X_fraud[:, 5:10] -= np.random.uniform(1.0, 3.0, size=(n_fraud, 5))

    # Combine and create labels
    X = np.vstack([X_legit, X_fraud])
    y = np.hstack([np.zeros(n_legit), np.ones(n_fraud)]).astype(int)

    # Shuffle
    indices = np.random.permutation(len(y))
    X, y = X[indices], y[indices]

    return X, y


def create_dataloader(features, labels, batch_size=32, shuffle=True):
    """Create a PyTorch DataLoader from numpy arrays."""
    dataset = FraudDataset(features, labels)
    use_cuda = torch.cuda.is_available()
    num_workers = 4 if use_cuda else 0
    # drop_last=True for training loaders (shuffle=True) prevents BatchNorm from
    # receiving a single-sample last batch when dataset size % batch_size == 1.
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        pin_memory=use_cuda,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
    )


if __name__ == "__main__":
    # Test dataset loading
    X_train, X_test, y_train, y_test = load_fraud_data()
    print(f"\nTrain shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")
    print(f"Train fraud ratio: {y_train.mean():.4f}")
    print(f"Test fraud ratio: {y_test.mean():.4f}")
