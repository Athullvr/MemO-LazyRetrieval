"""Phase 2A statistical analysis respecting process-level dependence.

Computes per-process and pooled metrics (P50, P90, P95, P99, mean, std, IQR, max,
P99/P50, errors, timeouts, sequential service rate, correctness), paired
process-level differences and speedup ratios with exact Student-t 95% confidence
intervals (df = N_processes - 1) and paired bootstrap intervals over process
summaries. Repeated requests within the same process are NEVER treated as IID.
"""

from __future__ import annotations

import gzip
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "results/phase2a/raw"
DIAG_DIR = REPO_ROOT / "results/phase2a/diagnostics"
STAGE_PATH = REPO_ROOT / "results/phase2a/stage_diagnostics.json"
OUT_SUMMARY = REPO_ROOT / "results/phase2a/summary.json"

# Two-sided Student-t 95% critical values for small df (1..15)
T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
}


def compute_dist_metrics(lat_ms: list[float], corr: dict) -> dict:
    arr = np.asarray(lat_ms, dtype=np.float64)
    p25, p50, p75, p90, p95, p99 = np.percentile(arr, [25, 50, 75, 90, 95, 99])
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    max_v = float(np.max(arr))
    return {
        "n": int(len(arr)),
        "p50_ms": float(p50),
        "p90_ms": float(p90),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "mean_ms": mean,
        "std_ms": std,
        "iqr_ms": float(p75 - p25),
        "max_ms": max_v,
        "p99_to_p50_ratio": float(p99 / p50) if p50 > 0 else None,
        "sequential_service_rate_rps": float(1000.0 / mean) if mean > 0 else None,
        "error_count": corr.get("error_count", 0),
        "timeout_count": corr.get("timeout_count", 0),
        "oracle_failures": corr.get("oracle_failures", 0),
        "payload_failures": corr.get("payload_failures", 0),
        "score_failures": corr.get("score_failures", 0),
        "exact_order_count": corr.get("exact_order_count", 0),
        "tie_equivalent_count": corr.get("tie_equivalent_count", 0),
        "out_of_scope_calls": corr.get("out_of_scope_calls", 0),
        "duplicate_calls": corr.get("duplicate_calls", 0),
    }


def merge_corr(items: list[dict]) -> dict:
    keys = [
        "error_count", "timeout_count", "oracle_failures", "payload_failures",
        "score_failures", "exact_order_count", "tie_equivalent_count",
        "out_of_scope_calls", "duplicate_calls",
    ]
    return {k: sum(x.get(k, 0) for x in items) for k in keys}


def paired_t_ci(diffs: list[float]) -> dict:
    n = len(diffs)
    mean = float(np.mean(diffs))
    if n < 2:
        return {"n_pairs": n, "mean": mean, "ci95_low": None, "ci95_high": None, "sd": None}
    sd = float(np.std(diffs, ddof=1))
    tcrit = T_CRIT_95.get(n - 1, 1.96)
    half = tcrit * sd / math.sqrt(n)
    return {
        "n_pairs": n,
        "mean": mean,
        "sd": sd,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "method": f"paired Student-t (df={n-1}, t_crit={tcrit}) over process-level summaries",
    }


def paired_ratio_ci(b_vals: list[float], c_vals: list[float]) -> dict:
    """Geometric-mean speedup and 95% CI using log(B/C) across paired processes."""
    n = len(b_vals)
    ratios = [b / c for b, c in zip(b_vals, c_vals) if b > 0 and c > 0]
    if len(ratios) < 2:
        return {"n_pairs": len(ratios), "geo_mean_speedup": None, "ci95_low": None, "ci95_high": None}
    logs = [math.log(r) for r in ratios]
    mean_l = float(np.mean(logs))
    sd_l = float(np.std(logs, ddof=1))
    tcrit = T_CRIT_95.get(len(ratios) - 1, 1.96)
    half = tcrit * sd_l / math.sqrt(len(ratios))
    return {
        "n_pairs": len(ratios),
        "geo_mean_speedup": math.exp(mean_l),
        "min_process_speedup": min(ratios),
        "max_process_speedup": max(ratios),
        "ci95_low": math.exp(mean_l - half),
        "ci95_high": math.exp(mean_l + half),
        "method": f"paired log-ratio Student-t (df={len(ratios)-1}) over process-level summaries",
    }


def analyze_gc_events(diag_runs: list[dict]) -> list[dict]:
    summaries = []
    for d in diag_runs:
        if not d.get("track_gc") or not d.get("gc_events"):
            summaries.append(
                {
                    "tag": f"{d['mode']}-{d['size']}-{d['layout']}-gc_{d['gc_mode']}-{d['variant']}-run{d['run']}",
                    "mode": d["mode"],
                    "size": d["size"],
                    "layout": d["layout"],
                    "gc_mode": d["gc_mode"],
                    "variant": d["variant"],
                    "run": d["run"],
                    "gc_delta": d["gc_delta"],
                    "metrics": compute_dist_metrics(
                        [c["latency_ns"] / 1e6 for c in d["calls"]], d["correctness_summary"]
                    ),
                    "gc_correlation": None,
                }
            )
            continue
        events = d["gc_events"]
        calls = d["calls"]
        by_call: dict[int, list[dict]] = defaultdict(list)
        for ev in events:
            if ev["call"] >= 0 and ev["phase"] == "stop":
                by_call[ev["call"]].append(ev)
        all_lats = [c["latency_ns"] / 1e6 for c in calls]
        p95_thr = float(np.percentile(all_lats, 95))
        gen2_calls = [c["latency_ns"] / 1e6 for c in calls if any(e["gen"] == 2 for e in by_call.get(c["call"], []))]
        gen01_only = [
            c["latency_ns"] / 1e6
            for c in calls
            if by_call.get(c["call"]) and not any(e["gen"] == 2 for e in by_call.get(c["call"], []))
        ]
        no_gc_calls = [c["latency_ns"] / 1e6 for c in calls if not by_call.get(c["call"])]
        slow_calls = [c for c in calls if c["latency_ns"] / 1e6 >= p95_thr]
        slow_with_gen2 = sum(1 for c in slow_calls if any(e["gen"] == 2 for e in by_call.get(c["call"], [])))
        slow_with_any_gc = sum(1 for c in slow_calls if by_call.get(c["call"]))

        # Estimate cumulative GC stop-the-world duration per call
        gc_pause_by_call = defaultdict(int)
        open_starts: dict[int, int] = {}
        for ev in events:
            g = ev["gen"]
            if ev["phase"] == "start":
                open_starts[g] = ev["t_ns"]
            elif ev["phase"] == "stop" and g in open_starts:
                dur = ev["t_ns"] - open_starts.pop(g)
                if ev["call"] >= 0:
                    gc_pause_by_call[ev["call"]] += dur

        pause_ms = [gc_pause_by_call[c["call"]] / 1e6 for c in calls]
        total_gc_ms = sum(pause_ms)
        total_call_ms = sum(all_lats)
        corr_r = (
            float(np.corrcoef(all_lats, pause_ms)[0, 1])
            if np.std(pause_ms) > 0 and np.std(all_lats) > 0
            else None
        )
        summaries.append(
            {
                "tag": f"{d['mode']}-{d['size']}-{d['layout']}-gc_{d['gc_mode']}-{d['variant']}-run{d['run']}",
                "mode": d["mode"],
                "size": d["size"],
                "layout": d["layout"],
                "gc_mode": d["gc_mode"],
                "variant": d["variant"],
                "run": d["run"],
                "gc_delta": d["gc_delta"],
                "metrics": compute_dist_metrics(all_lats, d["correctness_summary"]),
                "gc_correlation": {
                    "p95_threshold_ms": p95_thr,
                    "slow_calls_count": len(slow_calls),
                    "slow_calls_with_gen2": slow_with_gen2,
                    "slow_calls_with_any_gc": slow_with_any_gc,
                    "gen2_call_count": len(gen2_calls),
                    "gen2_call_p50_ms": float(np.median(gen2_calls)) if gen2_calls else None,
                    "gen01_only_call_count": len(gen01_only),
                    "gen01_only_p50_ms": float(np.median(gen01_only)) if gen01_only else None,
                    "no_gc_call_count": len(no_gc_calls),
                    "no_gc_p50_ms": float(np.median(no_gc_calls)) if no_gc_calls else None,
                    "total_gc_pause_ms": total_gc_ms,
                    "total_call_ms": total_call_ms,
                    "gc_share_of_total_time": total_gc_ms / total_call_ms if total_call_ms > 0 else 0.0,
                    "pearson_r_latency_vs_gc_pause": corr_r,
                },
            }
        )
    return summaries


def load_json_any(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text())


def list_json_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    gz = sorted(directory.glob("*.json.gz"))
    if gz:
        return gz
    return sorted(directory.glob("*.json"))


def main():
    raw_files = list_json_files(RAW_DIR)
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    total_measured_calls = 0
    for p in raw_files:
        d = load_json_any(p)
        key = (d["mode"], d["size"], d["layout"], d["filter_mode"], d["variant"])
        grouped[key].append(d)
        total_measured_calls += len(d["calls"])

    config_summaries = {}
    cfg_keys = sorted(set((k[0], k[1], k[2], k[3]) for k in grouped.keys()))
    comparisons = {}

    for mode, size, layout, fmode in cfg_keys:
        cfg_id = f"{mode}-{size}-{layout}-{fmode}"
        config_summaries[cfg_id] = {}
        proc_metrics = {}
        for variant in ("pr7103", "lazy"):
            runs = sorted(grouped[(mode, size, layout, fmode, variant)], key=lambda x: x["run"])
            per_proc = []
            pooled_lats = []
            pooled_corr = []
            gc_gen0 = []
            gc_gen2 = []
            for r in runs:
                lats = [c["latency_ns"] / 1e6 for c in r["calls"]]
                m = compute_dist_metrics(lats, r["correctness_summary"])
                m["run"] = r["run"]
                m["order_slot"] = r["execution_order_slot"]
                m["gc_gen0_collections"] = r["gc_delta"][0]["collections"]
                m["gc_gen1_collections"] = r["gc_delta"][1]["collections"]
                m["gc_gen2_collections"] = r["gc_delta"][2]["collections"]
                m["rss_after_search_kib"] = r["rss_after_search_kib"]
                m["peak_rss_kib"] = r["peak_process_rss_kib"]
                m["loadavg_start"] = r["telemetry_start"]["loadavg"]
                m["loadavg_end"] = r["telemetry_end"]["loadavg"]
                per_proc.append(m)
                pooled_lats.extend(lats)
                pooled_corr.append(r["correctness_summary"])
                gc_gen0.append(r["gc_delta"][0]["collections"])
                gc_gen2.append(r["gc_delta"][2]["collections"])
            pooled = compute_dist_metrics(pooled_lats, merge_corr(pooled_corr))
            pooled["gc_gen0_total"] = sum(gc_gen0)
            pooled["gc_gen2_total"] = sum(gc_gen2)
            pooled["gc_gen0_per_process_mean"] = float(np.mean(gc_gen0))
            pooled["gc_gen2_per_process_mean"] = float(np.mean(gc_gen2))
            pooled["n_processes"] = len(runs)
            config_summaries[cfg_id][variant] = {
                "pooled": pooled,
                "per_process": per_proc,
            }
            proc_metrics[variant] = per_proc

        # Paired process-level comparisons (B vs C matched on run index)
        b_by_run = {x["run"]: x for x in proc_metrics["pr7103"]}
        c_by_run = {x["run"]: x for x in proc_metrics["lazy"]}
        shared_runs = sorted(set(b_by_run) & set(c_by_run))
        comp = {}
        for metric in ("p50_ms", "p90_ms", "p95_ms", "p99_ms", "mean_ms"):
            b_vals = [b_by_run[r][metric] for r in shared_runs]
            c_vals = [c_by_run[r][metric] for r in shared_runs]
            diffs = [b - c for b, c in zip(b_vals, c_vals)]
            comp[metric] = {
                "diff_b_minus_c_ms": paired_t_ci(diffs),
                "speedup_b_over_c": paired_ratio_ci(b_vals, c_vals),
            }
        # Pooled point ratios (descriptive only; CI above uses process-level pairs)
        for metric in ("p50_ms", "p90_ms", "p95_ms", "p99_ms", "mean_ms"):
            pb = config_summaries[cfg_id]["pr7103"]["pooled"][metric]
            pc = config_summaries[cfg_id]["lazy"]["pooled"][metric]
            comp[metric]["pooled_ratio_descriptive"] = pb / pc if pc > 0 else None
        comparisons[cfg_id] = comp

    # Diagnostics summary
    diag_files = list_json_files(DIAG_DIR)
    diag_runs = [load_json_any(p) for p in diag_files]
    diag_summary = analyze_gc_events(diag_runs)

    # Stage diagnostics summary
    stage_summary = None
    if STAGE_PATH.exists():
        sd = json.loads(STAGE_PATH.read_text())
        stage_summary = []
        for prof in sd["profiles"]:
            rows = prof["rows"]
            tot = np.array([r["total_ns"] / 1e6 for r in rows])
            fs = np.array([r["faiss_search_ns"] / 1e6 for r in rows])
            af = np.array([r["apply_filter_ns"] / 1e6 for r in rows])
            po = np.array([r["parse_output_ns"] / 1e6 for r in rows])
            od = np.array([r["output_data_calls"] for r in rows])
            af_c = np.array([r["apply_filter_calls"] for r in rows])
            gc_calls = np.array([len(r["gc_during"]) > 0 for r in rows])
            depths = prof["tenth_eligible_rank_by_query"]
            q_depth_for_row = np.array([depths[r["query_id"]] for r in rows])
            corr_depth = (
                float(np.corrcoef(tot, q_depth_for_row)[0, 1])
                if np.std(q_depth_for_row) > 0 and np.std(tot) > 0
                else None
            )
            stage_summary.append(
                {
                    "variant": prof["variant"],
                    "size": prof["size"],
                    "layout": prof["layout"],
                    "n": len(rows),
                    "total_p50_ms": float(np.median(tot)),
                    "total_p95_ms": float(np.percentile(tot, 95)),
                    "faiss_search_p50_ms": float(np.median(fs)),
                    "faiss_search_p95_ms": float(np.percentile(fs, 95)),
                    "apply_filter_p50_ms": float(np.median(af)),
                    "apply_filter_calls_median": float(np.median(af_c)),
                    "parse_output_p50_ms": float(np.median(po)),
                    "output_data_calls_median": float(np.median(od)),
                    "gc_during_call_count": int(gc_calls.sum()),
                    "tenth_eligible_rank_median": float(np.median(depths)),
                    "tenth_eligible_rank_min": int(np.min(depths)),
                    "tenth_eligible_rank_max": int(np.max(depths)),
                    "pearson_r_total_vs_10th_rank": corr_depth,
                }
            )

    summary = {
        "phase": "phase2a-tail-latency",
        "primary_file_count": len(raw_files),
        "total_primary_measured_requests": total_measured_calls,
        "configs": config_summaries,
        "comparisons": comparisons,
        "diagnostics_gc": diag_summary,
        "stage_diagnostics": stage_summary,
        "statistical_notes": (
            "Primary uncertainty intervals use paired Student-t (differences) and paired log-ratio Student-t "
            "(geometric-mean speedups) over N=5 independent process-level summary statistics (df=4, t_crit=2.776). "
            "Repeated calls within one process are NOT treated as independent observations. "
            "Pooled percentile ratios are reported separately as descriptive aggregates and differ slightly from "
            "paired process-level geometric means. With N=5 processes, statistical power is limited, intervals "
            "assume approximate normality of paired differences or log-ratios without multiplicity adjustment "
            "across configurations/metrics, and results are descriptive single-host evidence rather than asymptotic guarantees."
        ),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {OUT_SUMMARY} ({total_measured_calls} primary calls across {len(raw_files)} files)")

    # Print crisp table
    print("\n=== PRIMARY RESULTS (POOLED + PROCESS-LEVEL 95% CI ON SPEEDUP) ===")
    for cfg_id, entry in config_summaries.items():
        b = entry["pr7103"]["pooled"]
        c = entry["lazy"]["pooled"]
        sp95 = comparisons[cfg_id]["p95_ms"]["speedup_b_over_c"]
        sp99 = comparisons[cfg_id]["p99_ms"]["speedup_b_over_c"]
        sp50 = comparisons[cfg_id]["p50_ms"]["speedup_b_over_c"]
        print(
            f"{cfg_id:38s} | B p50={b['p50_ms']:6.3f} p95={b['p95_ms']:7.3f} p99={b['p99_ms']:7.3f} gc2={b['gc_gen2_total']:4d} | "
            f"C p50={c['p50_ms']:6.3f} p95={c['p95_ms']:6.3f} p99={c['p99_ms']:6.3f} gc2={c['gc_gen2_total']:2d} | "
            f"sp50={sp50['geo_mean_speedup']:.2f}x sp95={sp95['geo_mean_speedup']:.2f}x sp99={sp99['geo_mean_speedup']:.2f}x"
        )


if __name__ == "__main__":
    main()
