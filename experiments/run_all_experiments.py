"""
run_all_experiments.py - Full experiment suite runner.
"""

import sys
import os
import argparse
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from centralized.train_baseline import main as run_centralized
from federated.run_simulation import run_federated_simulation


def run_centralized_lora(args):
    exp_dir = os.path.join(args.output_dir, "exp1_centralized_vs_federated")
    os.makedirs(exp_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("  EXPERIMENT: Centralized (LoRA)")
    print("=" * 70)
    sys.argv = [
        "",
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--lr", str(args.lr),
        "--use_lora",
        "--data_path", args.data_path,
        "--output_dir", exp_dir,
    ]
    run_centralized()


def run_noniid_impact(args):
    exp_dir = os.path.join(args.output_dir, "exp2_noniid_impact")
    os.makedirs(exp_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("  EXPERIMENT: Non-IID Impact (FedAvg over alpha)")
    print("=" * 70)

    for alpha in args.alphas:
        run_federated_simulation(
            strategy="fedavg",
            num_clients=args.num_clients,
            num_rounds=args.num_rounds,
            alpha=alpha,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            use_lora=True,
            min_pos_per_client=args.min_pos_per_client,
            max_train_samples=args.max_train_samples,
            max_batches_per_epoch=args.max_batches_per_epoch,
            data_path=args.data_path,
            output_dir=exp_dir,
        )


def run_fedavg_vs_fedprox(args):
    exp_dir = os.path.join(args.output_dir, "exp5_fedavg_vs_fedprox")
    os.makedirs(exp_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("  EXPERIMENT: FedAvg vs FedProx")
    print("=" * 70)

    for alpha in args.alphas:
        run_federated_simulation(
            strategy="fedavg",
            num_clients=args.num_clients,
            num_rounds=args.num_rounds,
            alpha=alpha,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            use_lora=True,
            min_pos_per_client=args.min_pos_per_client,
            max_train_samples=args.max_train_samples,
            max_batches_per_epoch=args.max_batches_per_epoch,
            data_path=args.data_path,
            output_dir=exp_dir,
        )
        for mu in args.mus:
            run_federated_simulation(
                strategy="fedprox",
                num_clients=args.num_clients,
                num_rounds=args.num_rounds,
                alpha=alpha,
                local_epochs=args.local_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                use_lora=True,
                proximal_mu=mu,
                min_pos_per_client=args.min_pos_per_client,
                max_train_samples=args.max_train_samples,
                max_batches_per_epoch=args.max_batches_per_epoch,
                data_path=args.data_path,
                output_dir=exp_dir,
            )


def run_client_scalability(args):
    exp_dir = os.path.join(args.output_dir, "exp4_scalability")
    os.makedirs(exp_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("  EXPERIMENT: Client Scalability")
    print("=" * 70)

    for n_clients in args.scalability_clients:
        run_federated_simulation(
            strategy="fedavg",
            num_clients=n_clients,
            num_rounds=args.scalability_rounds,
            alpha=args.scalability_alpha,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            use_lora=True,
            min_pos_per_client=args.min_pos_per_client,
            max_train_samples=args.max_train_samples,
            max_batches_per_epoch=args.max_batches_per_epoch,
            data_path=args.data_path,
            output_dir=exp_dir,
        )


def run_communication_rounds(args):
    exp_dir = os.path.join(args.output_dir, "exp3_communication_rounds")
    os.makedirs(exp_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("  EXPERIMENT: Communication Rounds")
    print("=" * 70)

    for rounds in args.round_sweep:
        run_federated_simulation(
            strategy="fedavg",
            num_clients=args.round_sweep_clients,
            num_rounds=rounds,
            alpha=args.round_sweep_alpha,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            use_lora=True,
            min_pos_per_client=args.min_pos_per_client,
            max_train_samples=args.max_train_samples,
            max_batches_per_epoch=args.max_batches_per_epoch,
            data_path=args.data_path,
            output_dir=exp_dir,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Run full fraud detection experiment suite")
    parser.add_argument("--data_path", type=str, default="data/creditcard.csv")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_clients", type=int, default=10)
    parser.add_argument("--num_rounds", type=int, default=30)
    parser.add_argument("--local_epochs", type=int, default=2)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.3, 0.5, 1.0])
    parser.add_argument("--mus", nargs="+", type=float, default=[0.01, 0.05, 0.1])
    parser.add_argument("--min_pos_per_client", type=int, default=10)
    parser.add_argument("--max_train_samples", type=int, default=20000)
    parser.add_argument("--max_batches_per_epoch", type=int, default=30)
    parser.add_argument("--scalability_clients", nargs="+", type=int, default=[2, 3, 5, 8, 10])
    parser.add_argument("--scalability_rounds", type=int, default=20)
    parser.add_argument("--scalability_alpha", type=float, default=0.5)
    parser.add_argument("--round_sweep", nargs="+", type=int, default=[5, 10, 20, 50])
    parser.add_argument("--round_sweep_clients", type=int, default=10)
    parser.add_argument("--round_sweep_alpha", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    start = time.time()
    run_centralized_lora(args)
    run_noniid_impact(args)
    run_fedavg_vs_fedprox(args)
    run_client_scalability(args)
    run_communication_rounds(args)
    elapsed = time.time() - start
    print(f"\nAll experiments complete in {elapsed/60:.1f} minutes. Results in {args.output_dir}/")


if __name__ == "__main__":
    main()
