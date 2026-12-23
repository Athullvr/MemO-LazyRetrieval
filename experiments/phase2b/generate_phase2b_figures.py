"""Generate monochrome publication-quality Matplotlib figures for Phase 2B."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = REPO_ROOT / "results/phase2b/summary.json"
PROBES_PATH = REPO_ROOT / "results/phase2b/probes.json"
FIG_DIR = REPO_ROOT / "docs/figures/phase2b"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.8,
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


def fig1_selectivity(s: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    nat_items = [
        ("0%", "A_sel_0pct_k10"),
        ("0.1%", "A_sel_0p1pct_nat_k10"),
        ("1%", "A_sel_1pct_nat_k10"),
        ("10%", "A_sel_10pct_nat_k10"),
        ("50%", "A_sel_50pct_nat_k10"),
        ("100%\n(filt.)", "A_sel_100pct_filtered_k10"),
        ("Unfilt.\n(ctrl)", "A_unfiltered_k10"),
    ]
    adv_items = [
        ("0%", "A_sel_0pct_k10"),
        ("0.1%", "A_sel_0p1pct_adv_k10"),
        ("1%", "A_sel_1pct_adv_k10"),
        ("10%", "A_sel_10pct_adv_k10"),
        ("50%", "A_sel_50pct_adv_k10"),
        ("100%\n(filt.)", "A_sel_100pct_filtered_k10"),
    ]
    for ax, title, items in [(axes[0], "A. Natural Layout", nat_items), (axes[1], "B. Adversarial Layout", adv_items)]:
        x = np.arange(len(items))
        for var, lbl, ls, mk, color in [
            ("pr7103", "B P50", "-", "o", "#111111"),
            ("lazy", "C P50", "--", "s", "#555555"),
        ]:
            ys = [s["configs"][cid][var]["pooled"]["p50_ms"] for _, cid in items]
            ax.plot(x, ys, linestyle=ls, marker=mk, color=color, linewidth=1.4, markersize=5, label=lbl)
        for var, lbl, ls, mk, color in [
            ("pr7103", "B P99", ":", "^", "#111111"),
            ("lazy", "C P99", "-.", "d", "#777777"),
        ]:
            ys = [s["configs"][cid][var]["pooled"]["p99_ms"] for _, cid in items]
            ax.plot(x, ys, linestyle=ls, marker=mk, color=color, linewidth=1.2, markersize=4.5, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in items])
        ax.set_yscale("log")
        ax.set_ylim(0.2, 260)
        ax.set_ylabel("Latency (ms, log scale)")
        ax.set_title(title)
        ax.legend(loc="lower left", ncol=2, frameon=True, edgecolor="#cccccc")

    fig.suptitle("Figure 1: Filter Selectivity Sweep (10,000 Records, top-k=10, FAISS Provider)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_selectivity_sweep.png")
    plt.close(fig)


def fig2_topk(s: dict):
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), sharey=True)
    panels = [
        (axes[0], "0.1% Eligible (10 matches)*", "0p1"),
        (axes[1], "10% Eligible (1,000 matches)", "10"),
        (axes[2], "100% Eligible (nonempty filter)", "100"),
    ]
    ks = [1, 10, 50, 100]
    for ax, title, tag in panels:
        cids = []
        for k in ks:
            if k == 10:
                cids.append("A_sel_100pct_filtered_k10" if tag == "100" else f"A_sel_{tag}pct_nat_k10")
            else:
                cids.append(f"B_sel_{tag}pct_nat_k{k}")
        x = np.arange(len(ks))
        for var, lbl, ls, mk, color in [
            ("pr7103", "B P50", "-", "o", "#111111"),
            ("lazy", "C P50", "--", "s", "#555555"),
            ("pr7103", "B P99", ":", "^", "#111111"),
            ("lazy", "C P99", "-.", "d", "#777777"),
        ]:
            metric = "p50_ms" if "P50" in lbl else "p99_ms"
            ys = [s["configs"][cid][var]["pooled"][metric] for cid in cids]
            ax.plot(x, ys, linestyle=ls, marker=mk, color=color, linewidth=1.3, markersize=4.8, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("top-k")
        ax.set_yscale("log")
        ax.set_ylim(0.7, 200)
        ax.set_title(title)
        if ax is axes[0]:
            ax.set_ylabel("Latency (ms, log scale)")
        ax.legend(loc="center right", fontsize=7.2, frameon=True, edgecolor="#cccccc")
    fig.suptitle("Figure 2: Top-k Sensitivity Across Selectivity Levels (*k=50, 100 have < top-k eligible records)", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_topk_sensitivity.png")
    plt.close(fig)


def fig3_payload(s: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    # Panel A: Uniform byte size (8 fixed keys)
    ax = axes[0]
    items_b = [("0 B", "C_bytes_0_keys8"), ("128 B", "C_bytes_128_keys8"), ("1 KB", "C_bytes_1024_keys8"), ("4 KB", "C_bytes_4096_keys8")]
    x = np.arange(len(items_b))
    w = 0.34
    bp = [s["configs"][cid]["pr7103"]["pooled"]["p50_ms"] for _, cid in items_b]
    cp = [s["configs"][cid]["lazy"]["pooled"]["p50_ms"] for _, cid in items_b]
    ax.bar(x - w / 2, bp, w, color="#222222", edgecolor="#000000", label="Baseline B P50")
    ax.bar(x + w / 2, cp, w, color="#cccccc", edgecolor="#000000", hatch="///", label="Variant C P50")
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in items_b])
    ax.set_ylim(0, max(bp) * 1.32)
    ax.set_ylabel("P50 Latency (ms)")
    ax.set_title("A. Blob Byte Size (Fixed 8 Top-Level Keys)")
    ax.legend(loc="upper left", frameon=True, edgecolor="#cccccc")

    # Panel B: Top-level key count & shallow-copy nesting
    ax = axes[1]
    items_k = [("4 keys\nflat", "C_keys_4_flat"), ("16 keys\nflat", "C_keys_16_flat"), ("64 keys\nflat", "C_keys_64_flat"), ("64 keys\n+10KB nested", "C_keys_64_nested10k")]
    x = np.arange(len(items_k))
    bp = [s["configs"][cid]["pr7103"]["pooled"]["p50_ms"] for _, cid in items_k]
    cp = [s["configs"][cid]["lazy"]["pooled"]["p50_ms"] for _, cid in items_k]
    ax.bar(x - w / 2, bp, w, color="#222222", edgecolor="#000000", label="Baseline B P50")
    ax.bar(x + w / 2, cp, w, color="#cccccc", edgecolor="#000000", hatch="///", label="Variant C P50")
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in items_k])
    ax.set_ylim(0, max(bp) * 1.32)
    ax.set_ylabel("P50 Latency (ms)")
    ax.set_title("B. Top-Level Key Count & Shallow Copy (0 B Blob)")
    ax.legend(loc="upper left", frameon=True, edgecolor="#cccccc")

    fig.suptitle("Figure 3: Payload Byte Size vs. Top-Level Key Count (Shallow dict.copy() Semantics)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_payload_sensitivity.png")
    plt.close(fig)


def fig4_stage_d(s: dict):
    items = [
        ("0%\nk=10", "D_mem0_0pct_k10"),
        ("0.1% adv\nk=100*", "D_mem0_0p1pct_adv_k100"),
        ("10% nat\nk=10", "D_mem0_10pct_nat_k10"),
        ("10% adv\nk=10", "D_mem0_10pct_adv_k10"),
        ("100% filt\nk=10", "D_mem0_100pct_filtered_k10"),
        ("100% filt\nk=100", "D_mem0_100pct_filtered_k100"),
    ]
    x = np.arange(len(items))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10.2, 4.2))
    series = [
        ("B P50", "pr7103", "p50_ms", "#333333", ""),
        ("B P99", "pr7103", "p99_ms", "#000000", "xxx"),
        ("C P50", "lazy", "p50_ms", "#dddddd", ""),
        ("C P99", "lazy", "p99_ms", "#999999", "///"),
    ]
    ymax = 0
    for idx, (lbl, var, metric, col, hat) in enumerate(series):
        vals = [s["configs"][cid][var]["pooled"][metric] for _, cid in items]
        ymax = max(ymax, max(vals))
        ax.bar(x + (idx - 1.5) * w, vals, w, color=col, edgecolor="#000000", linewidth=0.5, hatch=hat, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in items])
    ax.set_ylim(0, ymax * 1.25)
    ax.set_ylabel("End-to-End Latency (ms)")
    ax.set_title("Figure 4: Stage D — Boundary Validation via Memory.search (Real CPU MiniLM, 10,000 Records)")
    ax.legend(loc="upper left", ncol=4, frameon=True, edgecolor="#cccccc")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_stage_d_mem0_boundaries.png")
    plt.close(fig)


def fig5_allocation_and_scan(s: dict):
    if not PROBES_PATH.exists():
        return
    probes = {(p["config_id"], p["variant"]): p for p in json.loads(PROBES_PATH.read_text())["probes"]}
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))

    # Panel A: Traced Python peak memory across Stage A selectivity
    ax = axes[0]
    items = [
        ("0%", "A_sel_0pct_k10"),
        ("0.1%", "A_sel_0p1pct_nat_k10"),
        ("1%", "A_sel_1pct_nat_k10"),
        ("10%", "A_sel_10pct_nat_k10"),
        ("50%", "A_sel_50pct_nat_k10"),
        ("100%\n(filt.)", "A_sel_100pct_filtered_k10"),
    ]
    x = np.arange(len(items))
    w = 0.34
    bp = [probes[(cid, "pr7103")]["tracemalloc_q0_peak_bytes"] / 1e6 for _, cid in items]
    cp = [probes[(cid, "lazy")]["tracemalloc_q0_peak_bytes"] / 1e6 for _, cid in items]
    ax.bar(x - w / 2, bp, w, color="#222222", edgecolor="#000000", label="Baseline B")
    ax.bar(x + w / 2, cp, w, color="#cccccc", edgecolor="#000000", hatch="///", label="Variant C")
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in items])
    ax.set_ylim(0, max(bp) * 1.28)
    ax.set_ylabel("Traced Python Peak Allocation (MB)")
    ax.set_title("A. tracemalloc Peak Memory (Query 0, 10k Natural)")
    ax.legend(loc="upper right", frameon=True, edgecolor="#cccccc")

    # Panel B: Variant C P50 latency vs. median metadata filter evaluations across Stages A & B
    ax = axes[1]
    xs_flt, ys_lat, labels = [], [], []
    for cid, entry in s["configs"].items():
        if entry["meta"]["stage"] not in ("A", "B") or entry["meta"]["filter_mode"] != "scope":
            continue
        pr = probes.get((cid, "lazy"))
        if not pr:
            continue
        xs_flt.append(pr["apply_filter_calls_median"])
        ys_lat.append(entry["lazy"]["pooled"]["p50_ms"])
        labels.append(cid)
    ax.scatter(xs_flt, ys_lat, color="#111111", s=28, marker="o", alpha=0.85, label="Variant C configs (Stages A–B)")
    if len(xs_flt) >= 2:
        r = float(np.corrcoef(xs_flt, ys_lat)[0, 1])
        m, b_int = np.polyfit(xs_flt, ys_lat, 1)
        xline = np.linspace(min(xs_flt), max(xs_flt), 50)
        ax.plot(xline, m * xline + b_int, "--", color="#666666", linewidth=1.1, label=f"Linear fit (r = {r:.3f})")
    ax.set_xlabel("Median _apply_filters calls (scan depth)")
    ax.set_ylabel("Variant C P50 Latency (ms)")
    ax.set_title("B. Lazy P50 Latency vs. Candidate Scan Depth")
    ax.legend(loc="upper left", frameon=True, edgecolor="#cccccc")

    fig.suptitle("Figure 5: Allocation Peak (tracemalloc) and Candidate Scan-Depth Scaling", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_allocation_and_scan_depth.png")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    s = json.loads(SUMMARY_PATH.read_text())
    fig1_selectivity(s)
    fig2_topk(s)
    fig3_payload(s)
    fig4_stage_d(s)
    fig5_allocation_and_scan(s)
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"Wrote {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
