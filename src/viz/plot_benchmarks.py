"""Generate benchmark plots (runtime, speedup, efficiency, memory) from real CSV results.
Every figure here reads directly from benchmarks/results/*.csv — nothing is hand-drawn.
"""
from __future__ import annotations

import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIR = "benchmarks/results"
PLOTS_DIR = "benchmarks/plots"

COLORS = {1: "#5B7FDE", 2: "#3FA796", 4: "#E0A458", 8: "#D65DB1"}


def plot_kernel1_mp():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "kernel1_aggregation.csv"))
    os.makedirs(PLOTS_DIR, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    ax = axes[0]
    for p, sub in df.groupby("workers"):
        sub = sub.sort_values("n_months")
        ax.plot(sub["n_months"], sub["mean_time_s"], marker="o", label=f"{p} workers", color=COLORS.get(p))
    ax.set_xlabel("Dataset size (months, ~3M rows/month)")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("Kernel 1 (Aggregation): Runtime vs. Dataset Size\n[multiprocessing, 2 physical cores]")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    for m, sub in df.groupby("n_months"):
        sub = sub.sort_values("workers")
        ax.plot(sub["workers"], sub["speedup"], marker="o", label=f"{m} months")
    ideal = sorted(df["workers"].unique())
    ax.plot(ideal, ideal, "k--", alpha=0.4, label="ideal linear")
    ax.axvline(2, color="gray", linestyle=":", alpha=0.6)
    ax.text(2.05, ax.get_ylim()[1] * 0.9, "2 physical cores", fontsize=8, color="gray")
    ax.set_xlabel("Worker processes")
    ax.set_ylabel("Speedup S(p) = T(1)/T(p)")
    ax.set_title("Kernel 1: Speedup vs. Workers\n(measured, not assumed)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    for m, sub in df.groupby("n_months"):
        sub = sub.sort_values("workers")
        ax.plot(sub["workers"], sub["efficiency"], marker="o", label=f"{m} months")
    ax.axvline(2, color="gray", linestyle=":", alpha=0.6)
    ax.set_xlabel("Worker processes")
    ax.set_ylabel("Efficiency E(p) = S(p)/p")
    ax.set_title("Kernel 1: Parallel Efficiency vs. Workers")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "kernel1_aggregation_scaling.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


def plot_kernel1_mpi_vs_mp():
    mp = pd.read_csv(os.path.join(RESULTS_DIR, "kernel1_aggregation.csv"))
    mpi = pd.read_csv(os.path.join(RESULTS_DIR, "kernel1_aggregation_mpi.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    for m in sorted(set(mp["n_months"]).intersection(mpi["n_months"])):
        mp_sub = mp[mp["n_months"] == m].sort_values("workers")
        mpi_sub = mpi[mpi["n_months"] == m].sort_values("ranks")
        ax.plot(mp_sub["workers"], mp_sub["speedup"], marker="o", linestyle="-", label=f"multiprocessing, {m}mo")
        ax.plot(mpi_sub["ranks"], mpi_sub["speedup"], marker="s", linestyle="--", label=f"MPI, {m}mo")
    ax.axvline(2, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("Workers / MPI ranks")
    ax.set_ylabel("Speedup")
    ax.set_title("Kernel 1: multiprocessing vs. MPI speedup\n(same machine, same code path, same data)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for m, sub in mpi.groupby("n_months"):
        sub = sub.sort_values("ranks")
        ax.plot(sub["ranks"], sub["comm_overhead_pct"], marker="o", label=f"{m} months")
    ax.set_xlabel("MPI ranks")
    ax.set_ylabel("Communication time / total time (%)")
    ax.set_title("Kernel 1: MPI communication overhead")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "kernel1_mpi_vs_multiprocessing.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


def plot_kernel1_memory():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "kernel1_aggregation.csv"))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for m, sub in df.groupby("n_months"):
        sub = sub.sort_values("workers")
        ax.plot(sub["workers"], sub["peak_rss_mb"], marker="o", label=f"{m} months")
    ax.set_xlabel("Worker processes")
    ax.set_ylabel("Peak RSS (MB)")
    ax.set_title("Kernel 1: Memory usage vs. Workers")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "kernel1_memory.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


def plot_kernel2_granularity():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "kernel2_granularity.csv"))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for gran, sub in df.groupby("granularity"):
        sub = sub.sort_values("workers")
        ax.plot(sub["workers"], sub["speedup_vs_seq"], marker="o", label=gran)
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.6)
    ax.axvline(2, color="gray", linestyle=":", alpha=0.4)
    ax.set_xlabel("Worker processes")
    ax.set_ylabel("Speedup vs. sequential")
    ax.set_title("Kernel 2 (Optimization): fine- vs. coarse-grained\ntask parallelism — overhead dominates at this task size")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "kernel2_granularity.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


def plot_kernel3():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "kernel3_benchmark.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.plot(df["workers"], df["speedup"], marker="o", color=COLORS[2], label="measured speedup")
    ax.plot(df["workers"], df["workers"], "k--", alpha=0.4, label="ideal linear")
    ax.axvline(2, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("Worker processes")
    ax.set_ylabel("Speedup")
    ax.set_title("Kernel 3 (Scenario Simulation): Speedup\n(embarrassingly parallel — strongest speedup of the 3 kernels)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(df["workers"], df["efficiency"], marker="o", color=COLORS[4])
    ax.axvline(2, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("Worker processes")
    ax.set_ylabel("Efficiency")
    ax.set_title("Kernel 3: Parallel Efficiency")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "kernel3_scenario_scaling.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


def plot_cross_kernel_comparison():
    """The single most important figure: which kernel benefits most from parallelism?"""
    k1 = pd.read_csv(os.path.join(RESULTS_DIR, "kernel1_aggregation.csv"))
    k1_24 = k1[k1["n_months"] == 24].sort_values("workers")
    k2 = pd.read_csv(os.path.join(RESULTS_DIR, "kernel2_granularity.csv"))
    k2_fine = k2[k2["granularity"] == "fine (1 window/task)"].sort_values("workers")
    k3 = pd.read_csv(os.path.join(RESULTS_DIR, "kernel3_benchmark.csv")).sort_values("workers")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(k1_24["workers"], k1_24["speedup"], marker="o", label="Kernel 1: Aggregation (24mo, data-parallel)")
    ax.plot(k2_fine["workers"], k2_fine["speedup_vs_seq"], marker="s", label="Kernel 2: Optimization (task-parallel, fine-grained)")
    ax.plot(k3["workers"], k3["speedup"], marker="^", label="Kernel 3: Scenario simulation (embarrassingly parallel)")
    ax.plot([1, 2, 4, 8], [1, 2, 4, 8], "k--", alpha=0.3, label="ideal linear")
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.5)
    ax.axvline(2, color="gray", linestyle=":", alpha=0.4)
    ax.text(2.05, ax.get_ylim()[1] * 0.92, "2 physical cores", fontsize=8, color="gray")
    ax.set_xlabel("Worker processes")
    ax.set_ylabel("Speedup vs. sequential")
    ax.set_title("Which HPC kernel benefits most from parallelism?\n(same 2-core/7.8GB machine, all three measured)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "cross_kernel_speedup_comparison.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    plot_kernel1_mp()
    plot_kernel1_mpi_vs_mp()
    plot_kernel1_memory()
    plot_kernel2_granularity()
    plot_kernel3()
    plot_cross_kernel_comparison()
