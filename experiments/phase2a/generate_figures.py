"""Generate monochrome publication-quality Matplotlib figures for Phase 2A."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "results/phase2a/raw"
DIAG_DIR = REPO_ROOT / "results/phase2a/diagnostics"
SUMMARY_PATH = REPO_ROOT / "results/phase2a/summary.json"
FIG_DIR = REPO_ROOT / "docs/figures/phase2a"

# Clean monochrome research style
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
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


def _load_json_any(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text())


def load_pooled_lats(pattern_prefix: str) -> np.ndarray:
    vals = []
    files = sorted(RAW_DIR.glob(f"{pattern_prefix}-run*.json.gz")) or sorted(RAW_DIR.glob(f"{pattern_prefix}-run*.json"))
    for p in files:
        d = _load_json_any(p)
        vals.extend(c["latency_ns"] / 1e6 for c in d["calls"])
    return np.asarray(vals, dtype=np.float64)


def fig1_percentiles(summary: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    panels = [
        (
            axes[0],
            "FAISS Provider (10% Eligible, top-k=10)",
            [
                ("1k\nnatural", "provider-1000-natural-scope"),
                ("1k\nadvers.", "provider-1000-adversarial-scope"),
                ("10k\nnatural", "provider-10000-natural-scope"),
                ("10k\nadvers.", "provider-10000-adversarial-scope"),
            ],
            True,
        ),
        (
            axes[1],
            "Memory.search w/ Local MiniLM (10% Eligible, top-k=10)",
            [
                ("1k\nnatural", "mem0-real-1000-natural-scope"),
                ("1k\nadvers.", "mem0-real-1000-adversarial-scope"),
                ("10k\nnatural", "mem0-real-10000-natural-scope"),
                ("10k\nadvers.", "mem0-real-10000-adversarial-scope"),
            ],
            False,
        ),
    ]
    for ax, title, items, use_log in panels:
        x = np.arange(len(items))
        w = 0.13
        series = [
            ("B P50", "pr7103", "p50_ms", "#222222", ""),
            ("B P95", "pr7103", "p95_ms", "#555555", "///"),
            ("B P99", "pr7103", "p99_ms", "#000000", "xxx"),
            ("C P50", "lazy", "p50_ms", "#cccccc", ""),
            ("C P95", "lazy", "p95_ms", "#aaaaaa", "///"),
            ("C P99", "lazy", "p99_ms", "#888888", "xxx"),
        ]
        for idx, (label, var, metric, color, hatch) in enumerate(series):
            vals = [summary["configs"][cid][var]["pooled"][metric] for _, cid in items]
            offset = (idx - 2.5) * w
            ax.bar(
                x + offset,
                vals,
                w,
                label=label,
                color=color,
                edgecolor="#111111",
                linewidth=0.5,
                hatch=hatch,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in items])
        ax.set_ylabel("Latency (ms)")
        ax.set_title(title)
        if use_log:
            ax.set_yscale("log")
            ax.set_ylim(0.08, 420)
            ax.set_ylabel("Latency (ms, log scale)")
        else:
            ax.set_ylim(0, 275)
        ax.legend(loc="upper left", ncol=2, frameon=True, edgecolor="#cccccc")

    fig.suptitle("Figure 1: P50, P95, and P99 Latency Comparison (Baseline B vs. Lazy Variant C)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_percentile_comparison.png")
    plt.close(fig)


def fig2_ecdf():
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.8))
    panels = [
        (axes[0, 0], "Provider — 10k Natural", "provider-10000-natural-scope", True),
        (axes[0, 1], "Provider — 10k Adversarial", "provider-10000-adversarial-scope", True),
        (axes[1, 0], "Memory.search — 10k Natural", "mem0-real-10000-natural-scope", False),
        (axes[1, 1], "Memory.search — 10k Adversarial", "mem0-real-10000-adversarial-scope", False),
    ]
    for ax, title, prefix, use_log_x in panels:
        for var_short, label, ls, color in [
            ("b", "Baseline B (PR #7103)", "-", "#111111"),
            ("c", "Variant C (Lazy)", "--", "#666666"),
        ]:
            arr = np.sort(load_pooled_lats(f"{prefix}-{var_short}"))
            y = np.arange(1, len(arr) + 1) / len(arr)
            ax.step(arr, y, where="post", label=f"{label} (n={len(arr)})", linestyle=ls, color=color, linewidth=1.3)
        ax.axhline(0.95, color="#888888", linestyle=":", linewidth=0.8)
        ax.axhline(0.99, color="#444444", linestyle=":", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Latency (ms)" + (" [log scale]" if use_log_x else ""))
        ax.set_ylabel("Empirical CDF  F(x)")
        ax.set_ylim(0, 1.02)
        if use_log_x:
            ax.set_xscale("log")
        ax.legend(loc="lower right", frameon=True, edgecolor="#cccccc")

    fig.suptitle("Figure 2: Empirical Cumulative Latency Distributions (10,000 Records, 5 Processes Pooled)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ecdf.png")
    plt.close(fig)


def fig3_ccdf_tail():
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.8))
    panels = [
        (axes[0, 0], "Provider — 10k Natural (Tail)", "provider-10000-natural-scope", True),
        (axes[0, 1], "Provider — 10k Adversarial (Tail)", "provider-10000-adversarial-scope", True),
        (axes[1, 0], "Memory.search — 10k Natural (Tail)", "mem0-real-10000-natural-scope", False),
        (axes[1, 1], "Memory.search — 10k Adversarial (Tail)", "mem0-real-10000-adversarial-scope", False),
    ]
    for ax, title, prefix, use_log_x in panels:
        for var_short, label, ls, color in [
            ("b", "Baseline B (PR #7103)", "-", "#111111"),
            ("c", "Variant C (Lazy)", "--", "#666666"),
        ]:
            arr = np.sort(load_pooled_lats(f"{prefix}-{var_short}"))
            ccdf = 1.0 - (np.arange(len(arr)) / len(arr))
            ax.step(arr, ccdf, where="post", label=label, linestyle=ls, color=color, linewidth=1.35)
        ax.axhline(0.05, color="#888888", linestyle=":", linewidth=0.8, label="P95 (5% tail)")
        ax.axhline(0.01, color="#333333", linestyle="-.", linewidth=0.8, label="P99 (1% tail)")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.2)
        if use_log_x:
            ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel("Latency (ms)" + (" [log scale]" if use_log_x else ""))
        ax.set_ylabel("Survival  1 - F(x)  [log scale]")
        ax.legend(loc="lower left", fontsize=7.5, frameon=True, edgecolor="#cccccc")

    fig.suptitle("Figure 3: Complementary CDF Highlighting Tail Latency (10,000 Records)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_ccdf_tail.png")
    plt.close(fig)


def fig4_per_process(summary: dict):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6))
    panels = [
        (axes[0, 0], "Provider — 10k Natural", "provider-10000-natural-scope", True),
        (axes[0, 1], "Provider — 10k Adversarial", "provider-10000-adversarial-scope", True),
        (axes[1, 0], "Memory.search — 10k Natural", "mem0-real-10000-natural-scope", False),
        (axes[1, 1], "Memory.search — 10k Adversarial", "mem0-real-10000-adversarial-scope", False),
    ]
    for ax, title, cid, use_log in panels:
        for var, lbl, color, offset in [
            ("pr7103", "B", "#111111", -0.14),
            ("lazy", "C", "#777777", 0.14),
        ]:
            procs = summary["configs"][cid][var]["per_process"]
            runs = np.array([p["run"] for p in procs], dtype=float)
            p50 = [p["p50_ms"] for p in procs]
            p95 = [p["p95_ms"] for p in procs]
            p99 = [p["p99_ms"] for p in procs]
            ax.plot(runs + offset, p50, "o", color=color, markersize=5, label=f"{lbl} P50")
            ax.plot(runs + offset, p95, "s", color=color, markersize=5, markerfacecolor="white", label=f"{lbl} P95")
            ax.plot(runs + offset, p99, "^", color=color, markersize=5.5, label=f"{lbl} P99")
            for r, lo, hi in zip(runs + offset, p50, p99):
                ax.plot([r, r], [lo, hi], color=color, linewidth=1.0, alpha=0.8)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlabel("Independent process repetition")
        ax.set_ylabel("Latency (ms)" + (" [log]" if use_log else ""))
        ax.set_title(title)
        if use_log:
            ax.set_yscale("log")
        ax.legend(ncol=2, fontsize=7, frameon=True, edgecolor="#cccccc")

    fig.suptitle("Figure 4: Per-Process P50–P99 Latency Variation Across Independent Runs", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_per_process_variation.png")
    plt.close(fig)


def fig5_gc_diagnostics():
    # Use diag-provider-10000-natural-scope-gc_default-b-run1.json and gc_disabled counterpart
    def load_diag(name: str):
        p_gz = DIAG_DIR / f"{name}.gz"
        if p_gz.exists():
            return _load_json_any(p_gz)
        p = DIAG_DIR / name
        return _load_json_any(p) if p.exists() else None

    b_on = load_diag("diag-provider-10000-natural-scope-gc_default-b-run1.json")
    b_off = load_diag("diag-provider-10000-natural-scope-gc_disabled-b-run1.json")
    c_on = load_diag("diag-provider-10000-natural-scope-gc_default-c-run1.json")
    r_on = load_diag("diag-mem0-real-10000-natural-scope-gc_default-b-run1.json")
    r_off = load_diag("diag-mem0-real-10000-natural-scope-gc_disabled-b-run1.json")
    if not (b_on and b_off and c_on):
        return

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))

    # Panel A: Per-request latency trace for Baseline B with GC gen2 markers
    ax = axes[0]
    calls = b_on["calls"]
    xs = [c["call"] for c in calls]
    ys = [c["latency_ns"] / 1e6 for c in calls]
    gen2_calls = {e["call"] for e in (b_on.get("gc_events") or []) if e["phase"] == "stop" and e["gen"] == 2 and e["call"] >= 0}
    ax.plot(xs, ys, color="#777777", linewidth=0.7, label="Baseline B latency")
    gx = [x for x in xs if x in gen2_calls]
    gy = [y for x, y in zip(xs, ys) if x in gen2_calls]
    ax.scatter(gx, gy, color="#000000", s=22, marker="v", zorder=5, label=f"Gen-2 GC event (n={len(gx)})")
    ax.set_title("A. Provider 10k B: Latency vs. Gen-2 GC")
    ax.set_xlabel("Request index")
    ax.set_ylabel("Latency (ms)")
    ax.legend(fontsize=7.5, frameon=True, edgecolor="#cccccc")

    # Panel B: Latency ECDF — Provider 10k B (GC on vs GC off) vs C (GC on)
    ax = axes[1]
    for d, lbl, ls, color in [
        (b_on, "B — GC enabled", "-", "#111111"),
        (b_off, "B — GC disabled (diag)", "-.", "#555555"),
        (c_on, "C — GC enabled", "--", "#888888"),
    ]:
        arr = np.sort([c["latency_ns"] / 1e6 for c in d["calls"]])
        y = np.arange(1, len(arr) + 1) / len(arr)
        ax.step(arr, y, where="post", label=lbl, linestyle=ls, color=color, linewidth=1.35)
    ax.set_title("B. Provider 10k: GC-On vs. GC-Off")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Empirical CDF  F(x)")
    ax.legend(fontsize=7.5, frameon=True, edgecolor="#cccccc")

    # Panel C: P50/P95/P99 bars for GC-on vs GC-off on Memory.search 10k B (if available)
    ax = axes[2]
    if r_on and r_off:
        a_on = [c["latency_ns"] / 1e6 for c in r_on["calls"]]
        a_off = [c["latency_ns"] / 1e6 for c in r_off["calls"]]
        pcts = ["P50", "P95", "P99"]
        v_on = np.percentile(a_on, [50, 95, 99])
        v_off = np.percentile(a_off, [50, 95, 99])
        x = np.arange(3)
        w = 0.34
        ax.bar(x - w / 2, v_on, w, color="#222222", edgecolor="#000000", label="B — GC enabled")
        ax.bar(x + w / 2, v_off, w, color="#cccccc", edgecolor="#000000", hatch="///", label="B — GC disabled (diag)")
        ax.set_xticks(x)
        ax.set_xticklabels(pcts)
        ax.set_ylim(0, 275)
        ax.set_ylabel("Latency (ms)")
        ax.set_title("C. Memory.search 10k B: GC Effect")
        ax.legend(loc="upper left", fontsize=7.5, frameon=True, edgecolor="#cccccc")

    fig.suptitle("Figure 5: Diagnostic Analysis of Python Cyclic GC and Long-Tail Spikes", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_gc_diagnostics.png")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY_PATH.read_text())
    fig1_percentiles(summary)
    fig2_ecdf()
    fig3_ccdf_tail()
    fig4_per_process(summary)
    fig5_gc_diagnostics()
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"Wrote {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
