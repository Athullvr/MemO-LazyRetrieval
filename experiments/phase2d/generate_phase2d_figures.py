"""Generate 6 monochrome publication-quality Matplotlib figures for Phase 2D."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY = REPO_ROOT / "results/phase2d/summary.json"
FIG_DIR = REPO_ROOT / "docs/figures/phase2d"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.8,
    "grid.color": "#CCCCCC",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 180,
})

PRIMARY_PANELS = [
    ("provider", "nat10", "fixed", 16, "Provider 10% Natural (W=16)"),
    ("provider", "adv10", "fixed", 4, "Provider 10% Adversarial (W=4)"),
    ("mem0-real", "nat10", "fixed", 4, "Memory.search 10% Natural (W=4)"),
    ("mem0-real", "adv10", "fixed", 4, "Memory.search 10% Adversarial (W=4)"),
]


def get_series(s: dict, mode: str, wl: str, pat: str, w: int):
    items = [
        v for v in s["configs"].values()
        if v["meta"]["mode"] == mode
        and v["meta"]["workload"] == wl
        and v["meta"]["pattern"] == pat
        and v["meta"]["workers"] == w
    ]
    return sorted(items, key=lambda x: x["meta"]["offered_rate_rps"])


def fig1_offered_vs_completed(s: dict):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for ax, (mode, wl, pat, w, title) in zip(axes.flat, PRIMARY_PANELS):
        items = get_series(s, mode, wl, pat, w)
        xs = [it["meta"]["offered_rate_rps"] for it in items]
        yb = [it["pr7103"]["means"]["completed_ok_window_rps"] for it in items]
        yc = [it["lazy"]["means"]["completed_ok_window_rps"] for it in items]
        ax.plot(xs, xs, color="#AAAAAA", linestyle=":", linewidth=1.0, label="Ideal (y = x)")
        ax.plot(xs, yb, color="#000000", linestyle="--", marker="s", markersize=4.5, linewidth=1.4, label="Baseline B (PR #7103)")
        ax.plot(xs, yc, color="#444444", linestyle="-", marker="o", markersize=4.5, linewidth=1.6, label="Variant C (Lazy)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Offered load (req/s)")
        ax.set_ylabel("Completed-in-deadline (req/s)")
        ax.grid(True, which="both")
        ax.legend(fontsize=7.5, frameon=True)
    fig.suptitle("Phase 2D: Offered Load vs. Completed-in-Deadline Throughput (Open-Loop, N=5)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "fig1_offered_vs_completed_throughput.png")
    plt.close(fig)


def fig2_offered_vs_latency(s: dict):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for ax, (mode, wl, pat, w, title) in zip(axes.flat, PRIMARY_PANELS):
        items = get_series(s, mode, wl, pat, w)
        xs = [it["meta"]["offered_rate_rps"] for it in items]
        b95 = [it["pr7103"]["pooled"]["response_all_ms"]["p95"] for it in items]
        b99 = [it["pr7103"]["pooled"]["response_all_ms"]["p99"] for it in items]
        c95 = [it["lazy"]["pooled"]["response_all_ms"]["p95"] for it in items]
        c99 = [it["lazy"]["pooled"]["response_all_ms"]["p99"] for it in items]
        dl = items[0]["meta"]["deadline_s"] * 1000.0

        ax.plot(xs, b99, color="#000000", linestyle="-", marker="s", markersize=4, linewidth=1.4, label="B P99")
        ax.plot(xs, b95, color="#000000", linestyle="--", marker="s", markersize=3.5, linewidth=1.0, alpha=0.75, label="B P95")
        ax.plot(xs, c99, color="#666666", linestyle="-", marker="o", markersize=4, linewidth=1.5, label="C P99")
        ax.plot(xs, c95, color="#666666", linestyle="--", marker="o", markersize=3.5, linewidth=1.0, alpha=0.75, label="C P95")
        ax.axhline(dl, color="#333333", linestyle=":", linewidth=1.0, label=f"Deadline ({int(dl)} ms)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Offered load (req/s)")
        ax.set_ylabel("Response latency (ms)")
        ax.grid(True, which="both")
        ax.legend(fontsize=7, ncol=2, frameon=True)
    fig.suptitle("Phase 2D: Offered Load vs. P95 & P99 End-to-End Response Latency (Pooled)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "fig2_offered_vs_response_latency.png")
    plt.close(fig)


def fig3_queue_vs_service(s: dict):
    picks = [
        ("provider-nat10-fixed-w16-r10", "Prov Nat 10"),
        ("provider-nat10-fixed-w16-r100", "Prov Nat 100"),
        ("provider-nat10-fixed-w16-r4500", "Prov Nat 4500"),
        ("mem0-real-nat10-fixed-w4-r8", "Mem0 Nat 8"),
        ("mem0-real-nat10-fixed-w4-r60", "Mem0 Nat 60"),
        ("mem0-real-nat10-fixed-w4-r240", "Mem0 Nat 240"),
    ]
    picks = [(k, lbl) for k, lbl in picks if k in s["configs"]]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharey=True)
    y = np.arange(len(picks))
    for ax, var, vtitle in zip(axes, ("pr7103", "lazy"), ("Baseline B (PR #7103)", "Variant C (Lazy)")):
        qvals = [s["configs"][k][var]["pooled"]["queue_all_ms"]["p95"] or 0.0 for k, _ in picks]
        svals = [s["configs"][k][var]["pooled"]["service_all_ms"]["p95"] or 0.0 for k, _ in picks]
        ax.barh(y, svals, color="#333333", edgecolor="#000000", linewidth=0.5, label="Marginal Service P95 (ms)")
        ax.barh(y, qvals, left=svals, color="#BBBBBB", edgecolor="#000000", linewidth=0.5, hatch="///", label="Marginal Queueing P95 (ms)")
        max_tot = max(sv + qv for sv, qv in zip(svals, qvals))
        ax.set_xlim(0, max_tot * 1.24)
        for i, (sv, qv) in enumerate(zip(svals, qvals)):
            tot = sv + qv
            ax.text(tot + max_tot * 0.018, i, f"{tot:.1f}", va="center", fontsize=7.5)
        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, lbl in picks])
        ax.invert_yaxis()
        ax.set_xlabel("Latency (ms) — stacked marginal P95s")
        ax.set_title(vtitle)
        ax.grid(True, axis="x")
        ax.legend(fontsize=7.5, loc="lower right", frameon=True)
    fig.suptitle("Phase 2D: Marginal Queueing vs. Service P95 Across Load Regimes (note: different x-scales)", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG_DIR / "fig3_queue_vs_service_latency.png")
    plt.close(fig)


def fig4_queue_depth_timeseries(s: dict):
    panels = [
        ("provider-nat10-fixed-w16-r100", "Provider Nat10 @ 100 req/s (cap=64)"),
        ("provider-nat10-fixed-w16-r4500", "Provider Nat10 @ 4500 req/s (cap=64)"),
        ("mem0-real-nat10-fixed-w4-r60", "Memory.search Nat10 @ 60 req/s (cap=32)"),
        ("mem0-real-nat10-fixed-w4-r240", "Memory.search Nat10 @ 240 req/s (cap=32)"),
    ]
    panels = [(k, t) for k, t in panels if k in s["configs"]]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    for ax, (cid, title) in zip(axes.flat, panels):
        cfg = s["configs"][cid]
        qcap = cfg["meta"]["queue_capacity"]
        tb = np.asarray(cfg["pr7103"]["sample_queue_timeseries"]["t_ms"]) / 1000.0
        qb = cfg["pr7103"]["sample_queue_timeseries"]["qlen"]
        tc = np.asarray(cfg["lazy"]["sample_queue_timeseries"]["t_ms"]) / 1000.0
        qc = cfg["lazy"]["sample_queue_timeseries"]["qlen"]
        ax.plot(tb, qb, color="#000000", linestyle="--", linewidth=1.2, label="Baseline B")
        ax.plot(tc, qc, color="#555555", linestyle="-", linewidth=1.4, label="Variant C")
        ax.axhline(qcap, color="#888888", linestyle=":", linewidth=0.9, label=f"Queue cap ({qcap})")
        ax.axvline(cfg["meta"]["duration_s"], color="#AAAAAA", linestyle="-.", linewidth=0.8, label="Arrival end")
        ax.set_title(title)
        ax.set_xlabel("Elapsed time (s)")
        ax.set_ylabel("Queue depth (requests)")
        ax.set_ylim(-1, qcap * 1.12)
        ax.grid(True)
        ax.legend(fontsize=7, loc="best", frameon=True)
    fig.suptitle("Phase 2D: Queue Depth & Saturation Dynamics Over Time (Representative Run 1)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_DIR / "fig4_queue_depth_timeseries.png")
    plt.close(fig)


def fig5_rejection_timeout(s: dict):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0))
    for ax, (mode, wl, pat, w, title) in zip(axes.flat, PRIMARY_PANELS):
        items = get_series(s, mode, wl, pat, w)
        xs = [it["meta"]["offered_rate_rps"] for it in items]
        b_rej = [100.0 * it["pr7103"]["means"]["reject_rate"] for it in items]
        b_to = [100.0 * it["pr7103"]["means"]["timeout_rate"] for it in items]
        c_rej = [100.0 * it["lazy"]["means"]["reject_rate"] for it in items]
        c_to = [100.0 * it["lazy"]["means"]["timeout_rate"] for it in items]

        ax.plot(xs, b_rej, color="#000000", linestyle="-", marker="s", markersize=4, linewidth=1.3, label="B Rejected %")
        ax.plot(xs, b_to, color="#000000", linestyle=":", marker="x", markersize=5, linewidth=1.2, label="B Timeout %")
        ax.plot(xs, c_rej, color="#666666", linestyle="--", marker="o", markersize=4, linewidth=1.4, label="C Rejected %")
        ax.plot(xs, c_to, color="#888888", linestyle="-.", marker="^", markersize=4, linewidth=1.1, label="C Timeout %")
        ax.set_xscale("log")
        ax.set_ylim(-2, 105)
        ax.set_title(title)
        ax.set_xlabel("Offered load (req/s)")
        ax.set_ylabel("Share of offered requests (%)")
        ax.grid(True, which="both")
        ax.legend(fontsize=7, ncol=2, frameon=True)
    fig.suptitle("Phase 2D: Overload Rejection & Timeout Rates vs. Offered Load", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "fig5_rejection_and_timeout_rates.png")
    plt.close(fig)


def fig6_sustainable_capacity(s: dict):
    order = [
        ("provider-nat10-fixed-w16", "Provider Nat10 (W=16)"),
        ("provider-adv10-fixed-w4", "Provider Adv10 (W=4)"),
        ("provider-sparse0p1-fixed-w4", "Provider Sparse 0.1% (W=4)"),
        ("provider-unfiltered-fixed-w16", "Provider Unfiltered (W=16)"),
        ("mem0-real-nat10-fixed-w4", "Memory.search Nat10 (W=4)"),
        ("mem0-real-adv10-fixed-w4", "Memory.search Adv10 (W=4)"),
    ]
    order = [(k, lbl) for k, lbl in order if k in s["capacity_summary"]]
    y = np.arange(len(order))
    h = 0.36
    b_vals = [max(s["capacity_summary"][k]["pr7103"]["max_sustainable_offered_rps"], 0.1) for k, _ in order]
    c_vals = [max(s["capacity_summary"][k]["lazy"]["max_sustainable_offered_rps"], 0.1) for k, _ in order]
    ratios = [s["capacity_summary"][k]["sustainable_ratio_c_over_b_lower_bound"] for k, _ in order]

    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    ax.barh(y - h / 2, b_vals, height=h, color="#DDDDDD", edgecolor="#000000", linewidth=0.8, hatch="///", label="Baseline B (PR #7103)")
    ax.barh(y + h / 2, c_vals, height=h, color="#333333", edgecolor="#000000", linewidth=0.8, label="Variant C (Lazy)")
    ax.set_xscale("log")
    ax.set_xlim(4, 18000)
    for i, (bv, cv, r) in enumerate(zip(b_vals, c_vals, ratios)):
        ax.text(bv * 1.08, i - h / 2, f"{bv:.0f}", va="center", fontsize=7.5)
        rtxt = f"{cv:.0f} ({r:.1f}x)" if r is not None else f"{cv:.0f}"
        ax.text(cv * 1.08, i + h / 2, rtxt, va="center", fontsize=7.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in order])
    ax.invert_yaxis()
    ax.set_xlabel("Max tested sustainable offered rate (req/s, log scale)")
    ax.set_title("Phase 2D: Sustainable Open-Loop Throughput Capacity (N=5, Fixed Arrivals)")
    ax.grid(True, axis="x", which="both")
    ax.legend(fontsize=8.5, loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_sustainable_capacity.png")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    s = json.loads(SUMMARY.read_text())
    fig1_offered_vs_completed(s)
    fig2_offered_vs_latency(s)
    fig3_queue_vs_service(s)
    fig4_queue_depth_timeseries(s)
    fig5_rejection_timeout(s)
    fig6_sustainable_capacity(s)
    print("Generated 6 monochrome figures in", FIG_DIR)


if __name__ == "__main__":
    main()
