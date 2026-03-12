"""
plot_results.py - Generate research-quality plots from JSON result files.
"""

import os
import json
import glob
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 11,
    "font.family": "serif",
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})
sns.set_style("whitegrid")


COLORS = {
    "centralized": "#0B6E4F",
    "fedavg": "#E36414",
    "fedprox": "#3A86FF",
}


def load_all_results(results_dir):
    records = []
    for path in glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True):
        with open(path, "r") as f:
            payload = json.load(f)
        payload["_path"] = path
        records.append(payload)
    return records


def get_final_metric(result, metric):
    if "final_metrics" in result and metric in result["final_metrics"]:
        return result["final_metrics"][metric]
    if "metrics" in result and metric in result["metrics"] and result["metrics"][metric]:
        return result["metrics"][metric][-1][1]
    return None


def filter_results(records, prefix):
    return [r for r in records if prefix in r["_path"]]


def best_by_metric(records, metric):
    valid = [r for r in records if get_final_metric(r, metric) is not None]
    if not valid:
        return None
    return max(valid, key=lambda r: get_final_metric(r, metric))


def plot_centralized_vs_federated(records, output_dir):
    centralized_runs = [r for r in records if r.get("type") == "centralized"]
    fedavg_runs = [r for r in records if r.get("type") == "federated" and r.get("strategy") == "fedavg"]
    fedprox_runs = [r for r in records if r.get("type") == "federated" and r.get("strategy") == "fedprox"]
    if not centralized_runs or not fedavg_runs or not fedprox_runs:
        return

    c = best_by_metric(centralized_runs, "f1_score")
    f = best_by_metric(fedavg_runs, "f1_score")
    p = best_by_metric(fedprox_runs, "f1_score")

    metrics = ["accuracy", "f1_score", "recall", "pr_auc", "auc_roc"]
    labels = ["Accuracy", "F1 (tuned)", "Recall", "PR-AUC", "ROC-AUC"]
    xv = np.arange(len(metrics))
    width = 0.25

    plt.figure(figsize=(11, 6))
    for i, (name, run, color) in enumerate([
        ("Centralized (LoRA)", c, COLORS["centralized"]),
        ("FedAvg (best)", f, COLORS["fedavg"]),
        ("FedProx (best)", p, COLORS["fedprox"]),
    ]):
        vals = [get_final_metric(run, m) for m in metrics]
        plt.bar(xv + (i - 1) * width, vals, width=width, label=name, color=color)

    plt.xticks(xv, labels)
    plt.ylim(0, 1.02)
    plt.title("Centralized vs Federated Performance (Best Runs)")
    plt.ylabel("Score")
    plt.legend()
    plt.savefig(os.path.join(output_dir, "exp1_centralized_vs_federated.png"))
    plt.close()


def plot_noniid_impact(records, output_dir):
    runs = filter_results(records, "exp2_noniid_impact")
    if not runs:
        return
    rows = []
    for r in runs:
        rows.append((float(r["alpha"]), get_final_metric(r, "f1_score"), get_final_metric(r, "pr_auc"), get_final_metric(r, "recall")))
    rows = sorted(rows, key=lambda x: x[0])
    if not rows:
        return

    alpha = [x[0] for x in rows]
    f1 = [x[1] for x in rows]
    pr = [x[2] for x in rows]
    rec = [x[3] for x in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    axes[0].plot(alpha, f1, marker="o", color=COLORS["fedavg"])
    axes[0].set_title("F1 (Tuned) vs Dirichlet Alpha")
    axes[0].set_xlabel("Dirichlet alpha")
    axes[0].set_ylabel("F1")

    axes[1].plot(alpha, pr, marker="o", color=COLORS["fedprox"])
    axes[1].set_title("PR-AUC vs Dirichlet Alpha")
    axes[1].set_xlabel("Dirichlet alpha")
    axes[1].set_ylabel("PR-AUC")

    axes[2].plot(alpha, rec, marker="o", color=COLORS["centralized"])
    axes[2].set_title("Recall vs Dirichlet Alpha")
    axes[2].set_xlabel("Dirichlet alpha")
    axes[2].set_ylabel("Recall")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "exp2_noniid_impact.png"))
    plt.close()


def plot_communication_tradeoff(records, output_dir):
    runs = filter_results(records, "exp3_communication_rounds")
    if not runs:
        return
    rows = []
    for r in runs:
        rows.append((int(r["num_rounds"]), get_final_metric(r, "f1_score"), r.get("total_communication_bytes", 0) / (1024 * 1024)))
    rows = sorted(rows, key=lambda x: x[0])
    rounds = [x[0] for x in rows]
    f1 = [x[1] for x in rows]
    comm = [x[2] for x in rows]

    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax1.plot(rounds, f1, marker="o", color=COLORS["fedavg"], linewidth=2, label="F1 (tuned)")
    ax1.set_xlabel("Communication rounds")
    ax1.set_ylabel("F1 (tuned)", color=COLORS["fedavg"])
    ax1.tick_params(axis="y", labelcolor=COLORS["fedavg"])

    ax2 = ax1.twinx()
    ax2.bar(rounds, comm, alpha=0.25, color=COLORS["fedprox"], width=2.5, label="Total communication (MB)")
    ax2.set_ylabel("Communication (MB)", color=COLORS["fedprox"])
    ax2.tick_params(axis="y", labelcolor=COLORS["fedprox"])

    ax1.set_title("Communication Rounds vs F1 / Communication Cost")
    plt.savefig(os.path.join(output_dir, "exp3_communication_tradeoff.png"))
    plt.close()


def plot_client_scalability(records, output_dir):
    runs = filter_results(records, "exp4_scalability")
    if not runs:
        return
    rows = []
    for r in runs:
        rows.append((int(r["num_clients"]), get_final_metric(r, "f1_score"), r.get("total_time", 0.0)))
    rows = sorted(rows, key=lambda x: x[0])
    clients = [x[0] for x in rows]
    f1 = [x[1] for x in rows]
    runtime = [x[2] for x in rows]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(clients, f1, marker="o", linewidth=2, color=COLORS["fedavg"])
    axes[0].set_xlabel("Number of clients")
    axes[0].set_ylabel("F1 (tuned)")
    axes[0].set_title("Client Scalability: Performance")

    axes[1].bar(clients, runtime, color=COLORS["fedprox"], alpha=0.8)
    axes[1].set_xlabel("Number of clients")
    axes[1].set_ylabel("Runtime (s)")
    axes[1].set_title("Client Scalability: Runtime")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "exp4_client_scalability.png"))
    plt.close()


def plot_fedavg_vs_fedprox(records, output_dir):
    runs = filter_results(records, "exp5_fedavg_vs_fedprox")
    if not runs:
        return

    fedavg = [r for r in runs if r.get("strategy") == "fedavg"]
    fedprox = [r for r in runs if r.get("strategy") == "fedprox"]
    if not fedavg or not fedprox:
        return

    alphas = sorted({float(r["alpha"]) for r in fedavg})
    avg_f1, prox_f1, avg_pr, prox_pr = [], [], [], []
    for alpha in alphas:
        avg_run = best_by_metric([r for r in fedavg if float(r["alpha"]) == alpha], "f1_score")
        prox_run = best_by_metric([r for r in fedprox if float(r["alpha"]) == alpha], "f1_score")
        avg_f1.append(get_final_metric(avg_run, "f1_score") if avg_run else np.nan)
        prox_f1.append(get_final_metric(prox_run, "f1_score") if prox_run else np.nan)
        avg_pr.append(get_final_metric(avg_run, "pr_auc") if avg_run else np.nan)
        prox_pr.append(get_final_metric(prox_run, "pr_auc") if prox_run else np.nan)

    x = np.arange(len(alphas))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(x - width / 2, avg_f1, width, label="FedAvg", color=COLORS["fedavg"])
    axes[0].bar(x + width / 2, prox_f1, width, label="FedProx", color=COLORS["fedprox"])
    axes[0].set_title("FedAvg vs FedProx: F1 (Tuned)")
    axes[0].set_xlabel("Dirichlet alpha")
    axes[0].set_ylabel("F1")
    axes[0].set_xticks(x, [str(a) for a in alphas])
    axes[0].legend()

    axes[1].bar(x - width / 2, avg_pr, width, label="FedAvg", color=COLORS["fedavg"])
    axes[1].bar(x + width / 2, prox_pr, width, label="FedProx", color=COLORS["fedprox"])
    axes[1].set_title("FedAvg vs FedProx: PR-AUC")
    axes[1].set_xlabel("Dirichlet alpha")
    axes[1].set_ylabel("PR-AUC")
    axes[1].set_xticks(x, [str(a) for a in alphas])
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "exp5_fedavg_vs_fedprox.png"))
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate plots from experiment JSON files")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--output_dir", type=str, default="results/plots")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    records = load_all_results(args.results_dir)
    if not records:
        print("No JSON results found.")
        return

    plot_centralized_vs_federated(records, args.output_dir)
    plot_noniid_impact(records, args.output_dir)
    plot_communication_tradeoff(records, args.output_dir)
    plot_client_scalability(records, args.output_dir)
    plot_fedavg_vs_fedprox(records, args.output_dir)
    print(f"Plots saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
