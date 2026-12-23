"""Generate monochrome publication-quality Matplotlib figures for Phase 2C."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = REPO_ROOT / "results/phase2c/summary.json"
FIG_DIR = REPO_ROOT / "docs/figures/phase2c"
CONCS = [1, 2, 4, 8, 16]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#d0d0d0",
        "grid.linestyle": ":",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def fig1_throughput(s: dict):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6), sharex=True)
    panels = [
        (axes[0, 0], "Provider — 10% Natural", "provider", "nat10", True),
        (axes[0, 1], "Provider — 10% Adversarial", "provider", "adv10", True),
        (axes[1, 0], "Memory.search — 10% Natural", "mem0-real", "nat10", False),
        (axes[1, 1], "Memory.search — 0.1% Adversarial", "mem0-real", "sparse0p1", False),
    ]
    for ax, title, mode, wl, log_y in panels:
        for var, lbl, ls, mk, col in [("pr7103", "Baseline B", "-", "o", "#111111"), ("lazy", "Variant C", "--", "s", "#666666")]:
            ys = [s["configs"][f"{mode}-{wl}-c{c}"][var]["pooled"]["throughput_rps_mean"] for c in CONCS]
            ax.plot(CONCS, ys, linestyle=ls, marker=mk, color=col, linewidth=1.4, markersize=5, label=lbl)
        ax.set_xticks(CONCS)
        ax.set_xticklabels([str(c) for c in CONCS])
        ax.set_title(title)
        ax.set_ylabel("Throughput (req/s)" + (" [log]" if log_y else ""))
        if log_y:
            ax.set_yscale("log")
        if ax in (axes[1, 0], axes[1, 1]):
            ax.set_xlabel("Concurrent worker threads")
        ax.legend(loc="best", frameon=True, edgecolor="#cccccc")
    fig.suptitle("Figure 1: Closed-Loop Concurrent Throughput vs. Concurrency (10k Records, top-k=10)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_throughput_vs_concurrency.png")
    plt.close(fig)


def fig2_latency(s: dict):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6), sharex=True)
    panels = [
        (axes[0, 0], "Provider — 10% Natural", "provider", "nat10"),
        (axes[0, 1], "Provider — 0.1% Adversarial", "provider", "sparse0p1"),
        (axes[1, 0], "Memory.search — 10% Natural", "mem0-real", "nat10"),
        (axes[1, 1], "Memory.search — 0.1% Adversarial", "mem0-real", "sparse0p1"),
    ]
    for ax, title, mode, wl in panels:
        for var, metric, lbl, ls, mk, col in [
            ("pr7103", "p50_ms", "B P50", "-", "o", "#111111"),
            ("pr7103", "p99_ms", "B P99", ":", "^", "#111111"),
            ("lazy", "p50_ms", "C P50", "--", "s", "#666666"),
            ("lazy", "p99_ms", "C P99", "-.", "d", "#777777"),
        ]:
            ys = [s["configs"][f"{mode}-{wl}-c{c}"][var]["pooled"][metric] for c in CONCS]
            ax.plot(CONCS, ys, linestyle=ls, marker=mk, color=col, linewidth=1.25, markersize=4.5, label=lbl)
        ax.set_xticks(CONCS)
        ax.set_xticklabels([str(c) for c in CONCS])
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_ylabel("Latency (ms, log scale)")
        if ax in (axes[1, 0], axes[1, 1]):
            ax.set_xlabel("Concurrent worker threads")
        ax.legend(loc="upper left", ncol=2, fontsize=7.0, frameon=True, edgecolor="#cccccc")
    fig.suptitle("Figure 2: P50 and P99 Request Latency vs. Concurrency", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_latency_vs_concurrency.png")
    plt.close(fig)


def fig3_speedup_ratio(s: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=False)
    for ax, mode, title in [(axes[0], "provider", "A. FAISS Provider (C / B Throughput)"), (axes[1], "mem0-real", "B. Memory.search (C / B Throughput)")]:
        for wl, lbl, ls, mk, col in [
            ("nat10", "10% Natural", "-", "o", "#111111"),
            ("adv10", "10% Adversarial", "--", "s", "#444444"),
            ("sparse0p1", "0.1% Adversarial", ":", "^", "#777777"),
            ("unfiltered", "Unfiltered ctrl", "-.", "d", "#999999"),
        ]:
            if f"{mode}-{wl}-c1" not in s["comparisons"]:
                continue
            ys = [s["comparisons"][f"{mode}-{wl}-c{c}"]["throughput_ratio_c_over_b"]["geo_mean"] for c in CONCS]
            ax.plot(CONCS, ys, linestyle=ls, marker=mk, color=col, linewidth=1.35, markersize=5, label=lbl)
        ax.axhline(1.0, color="#000000", linewidth=0.7, linestyle=":")
        ax.set_xticks(CONCS)
        ax.set_xticklabels([str(c) for c in CONCS])
        ax.set_xlabel("Concurrent worker threads")
        ax.set_ylabel("Paired Throughput Ratio (C / B)")
        ax.set_title(title)
        ax.legend(loc="best", frameon=True, edgecolor="#cccccc")
    fig.suptitle("Figure 3: Variant C vs. Baseline B Concurrent Throughput Improvement", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_throughput_ratio.png")
    plt.close(fig)


def fig4_gc_under_concurrency(s: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    for ax, mode, title in [(axes[0], "provider", "A. Provider 10% Natural (Total Gen-2 GC)"), (axes[1], "mem0-real", "B. Memory.search 10% Natural (Total Gen-2 GC)")]:
        x = np.arange(len(CONCS))
        w = 0.35
        bg = [s["configs"][f"{mode}-nat10-c{c}"]["pr7103"]["pooled"]["gc_gen2_total"] for c in CONCS]
        cg = [s["configs"][f"{mode}-nat10-c{c}"]["lazy"]["pooled"]["gc_gen2_total"] for c in CONCS]
        ax.bar(x - w / 2, bg, w, color="#222222", edgecolor="#000000", label="Baseline B")
        ax.bar(x + w / 2, cg, w, color="#cccccc", edgecolor="#000000", hatch="///", label="Variant C")
        ax.set_xticks(x)
        ax.set_xticklabels([f"C={c}" for c in CONCS])
        ax.set_ylim(0, max(bg) * 1.25)
        ax.set_ylabel("Total Gen-2 GC Collections (all reps)")
        ax.set_title(title)
        ax.legend(loc="upper left", frameon=True, edgecolor="#cccccc")
    fig.suptitle("Figure 4: Python Gen-2 Cyclic Garbage Collection Under Concurrent Retrieval", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_gc_concurrency.png")
    plt.close(fig)


def fig5_correctness_errors(s: dict):
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    cats = ["Errors", "Timeouts", "Oracle\nFail", "Payload\nFail", "Isolation\nFail", "Score\nFail", "Out-of-\nScope", "Duplicates"]
    keys = ["error_count", "timeout_count", "oracle_failures", "payload_failures", "isolation_failures", "score_failures", "out_of_scope_calls", "duplicate_calls"]
    vals = [s["global_correctness"].get(k, 0) for k in keys]
    ax.bar(cats, vals, color="#222222", edgecolor="#000000", width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.03, str(v), ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(1.0, max(vals) * 1.3))
    ax.set_ylabel("Violation Count")
    ax.set_title(f"Figure 5: Correctness, Isolation, and Error Counts Across {s['total_measured_requests']:,} Concurrent Requests")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_correctness_and_errors.png")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    s = json.loads(SUMMARY_PATH.read_text())
    fig1_throughput(s)
    fig2_latency(s)
    fig3_speedup_ratio(s)
    fig4_gc_under_concurrency(s)
    fig5_correctness_errors(s)
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"Wrote {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
