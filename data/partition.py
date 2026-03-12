"""
partition.py - Non-IID Data Partitioning for Federated Learning
================================================================
Implements Dirichlet-based data partitioning to simulate heterogeneous
(non-IID) data distributions across federated clients.

In real-world federated fraud detection, each bank has different:
- Customer demographics → different transaction patterns
- Fraud types → different fraud signatures  
- Transaction volumes → different dataset sizes

The Dirichlet distribution parameter alpha controls heterogeneity:
- alpha → ∞: IID (uniform distribution across clients)
- alpha = 1.0: Mild heterogeneity
- alpha = 0.5: Moderate heterogeneity  
- alpha = 0.1: Severe heterogeneity (each client dominated by one class)
"""

import numpy as np
from typing import List, Tuple, Dict


def partition_data_dirichlet(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    alpha: float = 0.5,
    random_state: int = 42,
    min_pos_per_client: int = 10,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Partition data across clients using Dirichlet distribution.
    
    This is the standard approach for creating non-IID splits in
    federated learning research (Hsu et al., 2019).
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Label array (n_samples,)
        num_clients: Number of federated clients (simulated banks)
        alpha: Dirichlet concentration parameter (lower = more non-IID)
        random_state: Random seed for reproducibility
        min_pos_per_client: Minimum positive samples per client (if possible)
    
    Returns:
        List of (X_client, y_client) tuples, one per client
    """
    rng = np.random.default_rng(random_state)

    n_classes = len(np.unique(y))

    # Group sample indices by class
    class_indices = {c: np.where(y == c)[0] for c in range(n_classes)}
    for c in class_indices:
        rng.shuffle(class_indices[c])

    # Sample Dirichlet proportions for each class
    # Each class's samples are distributed across clients according to
    # a Dirichlet-drawn proportion vector
    client_indices = [[] for _ in range(num_clients)]

    # Ensure a minimum count of positive samples per client before Dirichlet assignment
    if 1 in class_indices:
        pos_indices = class_indices[1]
        requested_min_pos = max(0, int(min_pos_per_client))
        effective_min_pos = requested_min_pos
        if num_clients * requested_min_pos > len(pos_indices):
            effective_min_pos = len(pos_indices) // num_clients
            print(
                f"WARNING: Requested min_pos_per_client={requested_min_pos} is infeasible "
                f"for {len(pos_indices)} positives across {num_clients} clients. "
                f"Reducing to {effective_min_pos}."
            )

        cursor = 0
        if effective_min_pos > 0:
            target_counts = [0] * num_clients
            while cursor < len(pos_indices):
                progressed = False
                for client_id in range(num_clients):
                    if target_counts[client_id] >= effective_min_pos or cursor >= len(pos_indices):
                        continue
                    client_indices[client_id].append(int(pos_indices[cursor]))
                    target_counts[client_id] += 1
                    cursor += 1
                    progressed = True
                if not progressed:
                    break
        class_indices[1] = pos_indices[cursor:]

    for c in range(n_classes):
        indices = class_indices[c]
        if len(indices) == 0:
            continue

        # Draw proportions from Dirichlet distribution
        proportions = rng.dirichlet([alpha] * num_clients)
        proportions = np.maximum(proportions, 1e-5)
        proportions = proportions / proportions.sum()

        # Split indices according to proportions
        split_points = (np.cumsum(proportions) * len(indices)).astype(int)[:-1]
        splits = np.split(indices, split_points)

        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())

    # Create client datasets
    client_data = []
    for client_id in range(num_clients):
        idx = np.array(client_indices[client_id])
        rng.shuffle(idx)
        client_data.append((X[idx], y[idx]))

    return client_data


def partition_data_iid(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    random_state: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Partition data into IID (identically distributed) splits.
    
    Each client receives a random, roughly equal subset of the data.
    Used as a baseline comparison against non-IID partitioning.
    
    Args:
        X: Feature matrix
        y: Label array
        num_clients: Number of clients
        random_state: Random seed
    
    Returns:
        List of (X_client, y_client) tuples
    """
    np.random.seed(random_state)

    indices = np.random.permutation(len(y))
    splits = np.array_split(indices, num_clients)

    client_data = []
    for split in splits:
        client_data.append((X[split], y[split]))

    return client_data


def get_partition_statistics(
    client_data: List[Tuple[np.ndarray, np.ndarray]]
) -> Dict:
    """
    Compute statistics about the data partition for reporting.
    
    Returns:
        Dictionary with partition statistics for each client
    """
    stats = {
        "num_clients": len(client_data),
        "clients": []
    }

    total_samples = sum(len(y) for _, y in client_data)

    for i, (X, y) in enumerate(client_data):
        n_samples = len(y)
        n_fraud = int(y.sum())
        n_legit = n_samples - n_fraud
        fraud_ratio = y.mean() if n_samples > 0 else 0

        stats["clients"].append({
            "client_id": i,
            "n_samples": n_samples,
            "n_fraud": n_fraud,
            "n_legit": n_legit,
            "fraud_ratio": float(fraud_ratio),
            "data_share": n_samples / total_samples
        })

    return stats


def print_partition_summary(client_data: List[Tuple[np.ndarray, np.ndarray]], alpha: float = None):
    """Print a formatted summary of the data partition."""
    stats = get_partition_statistics(client_data)
    
    header = f"\n{'='*60}"
    header += f"\n  Data Partition Summary ({stats['num_clients']} clients)"
    if alpha is not None:
        header += f" | Dirichlet alpha = {alpha}"
    header += f"\n{'='*60}"
    print(header)
    
    print(f"  {'Client':<10} {'Samples':<10} {'Legit':<10} {'Fraud':<10} {'Fraud%':<10} {'Share%':<10}")
    print(f"  {'-'*58}")
    
    for c in stats["clients"]:
        print(f"  Client {c['client_id']:<3} {c['n_samples']:<10} {c['n_legit']:<10} "
              f"{c['n_fraud']:<10} {c['fraud_ratio']*100:<10.2f} {c['data_share']*100:<10.1f}")
    
    print(f"{'='*60}\n")


if __name__ == "__main__":
    # Demonstrate partitioning with different alpha values
    from datasets import load_fraud_data

    X_train, X_test, y_train, y_test = load_fraud_data()

    for alpha in [0.1, 0.5, 1.0, 10.0]:
        client_data = partition_data_dirichlet(X_train, y_train, num_clients=5, alpha=alpha)
        print_partition_summary(client_data, alpha=alpha)
