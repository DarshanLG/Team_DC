# Federated Fine-Tuning with LoRA for Distributed Fraud Detection

**A Comparative Study of FedAvg and FedProx Under Non-IID Financial Data**

Distributed Computing Course | Computer Engineering and Computer Science Department  
California State University, Long Beach | Spring 2026  
Instructor: Dr. Pooria Yaghini

---

## Project Overview

This project implements a federated learning framework for fine-tuning language models on financial fraud detection data. Multiple simulated banking institutions (clients) collaboratively train a shared model **without exchanging raw transaction data**, preserving customer privacy.

We compare two federated aggregation strategies:
- **FedAvg** (Federated Averaging) — the standard baseline
- **FedProx** (Federated Proximal) — designed for heterogeneous (non-IID) data

Both use **LoRA** (Low-Rank Adaptation) for parameter-efficient fine-tuning, drastically reducing communication overhead.

## Architecture

```
┌─────────────────────────────────────────────────┐
│                 Flower Server                     │
│          (FedAvg / FedProx Aggregation)          │
│                                                   │
│   Receives LoRA weights → Aggregates → Broadcasts │
└────────┬──────────┬──────────┬───────────────────┘
         │          │          │
    ┌────▼───┐ ┌────▼───┐ ┌────▼───┐
    │Client 1│ │Client 2│ │Client 3│  ... (N clients)
    │ Bank A │ │ Bank B │ │ Bank C │
    │        │ │        │ │        │
    │Local   │ │Local   │ │Local   │
    │LoRA    │ │LoRA    │ │LoRA    │
    │Training│ │Training│ │Training│
    └────────┘ └────────┘ └────────┘
    (Non-IID)  (Non-IID)  (Non-IID)
```

## Setup

### Prerequisites
- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/federated-fraud-detection.git
cd federated-fraud-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Run Centralized Baseline
```bash
python centralized/train_baseline.py --epochs 10 --batch_size 16
```

### 2. Run Federated Learning (FedAvg)
```bash
python federated/run_simulation.py --strategy fedavg --num_clients 5 --num_rounds 20
```

### 3. Run Federated Learning (FedProx)
```bash
python federated/run_simulation.py --strategy fedprox --num_clients 5 --num_rounds 20 --proximal_mu 0.1
```

### 4. Run All Experiments
```bash
python experiments/run_all_experiments.py
```

### 5. Generate Charts
```bash
python experiments/plot_results.py
```

## Experiments

| # | Experiment | Description |
|---|-----------|-------------|
| 1 | Centralized vs. Federated | Compare accuracy of centralized training vs FL |
| 2 | Non-IID Impact | Vary data heterogeneity (Dirichlet α = 0.1, 0.5, 1.0) |
| 3 | Communication Rounds | Accuracy vs. communication cost trade-off |
| 4 | Client Scalability | Performance with 2, 3, 5, 8, 10 clients |
| 5 | FedAvg vs. FedProx | Comparative analysis under non-IID conditions |

## Project Structure

```
federated-fraud-detection/
├── README.md
├── requirements.txt
├── centralized/
│   ├── train_baseline.py       # Centralized training (control)
│   └── evaluate.py             # Evaluation metrics
├── federated/
│   ├── server.py               # Flower server + FedAvg/FedProx
│   ├── client.py               # Flower client + local LoRA training
│   └── run_simulation.py       # Launch FL simulation
├── data/
│   ├── partition.py            # Non-IID data splitting (Dirichlet)
│   └── datasets.py            # Dataset loading utilities
├── experiments/
│   ├── run_all_experiments.py  # Automate all 5 experiments
│   └── plot_results.py         # Generate publication-quality charts
└── results/                    # Output charts and logs
```

## References

1. McMahan et al. (2017) - "Communication-Efficient Learning of Deep Networks from Decentralized Data"
2. Hu et al. (2022) - "LoRA: Low-Rank Adaptation of Large Language Models"
3. Beutel et al. (2020) - "Flower: A Friendly Federated Learning Framework"
4. Li et al. (2020) - "Federated Optimization in Heterogeneous Networks" (FedProx)
5. Zhao et al. (2018) - "Federated Learning with Non-IID Data"

## License

This project is for academic purposes as part of the Distributed Computing course at CSULB.
