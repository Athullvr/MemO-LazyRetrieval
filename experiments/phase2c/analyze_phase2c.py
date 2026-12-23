"""Phase 2C statistical analysis respecting process-level dependence."""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "results/phase2c"
SUMMARY_PATH = OUT_DIR / "summary.json"

T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}


def load_json_any(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text())


def list_json_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    gz = sorted(directory.glob("*.json.gz"))
    return gz if gz else sorted(directory.glob("*.json"))


def paired_ratio_ci(vals_num: list[float], vals_den: list[float]) -> dict:
    ratios = [a / b for a, b in zip(vals_num, vals_den) if a > 0 and b > 0]
    if len(ratios) < 2:
        return {"n_pairs": len(ratios), "geo_mean": ratios[0] if ratios else None, "ci95_low": None, "ci95_high": None}
    logs = [math.log(r) for r in ratios]
    ml = float(np.mean(logs))
    sd = float(np.std(logs, ddof=1))
    tc = T_CRIT_95.get(len(ratios) - 1, 1.96)
    half = tc * sd / math.sqrt(len(ratios))
    return {
        "n_pairs": len(ratios),
        "geo_mean": math.exp(ml),
        "ci95_low": math.exp(ml - half),
        "ci95_high": math.exp(ml + half),
        "min_ratio": min(ratios),
        "max_ratio": max(ratios),
    }


def merge_corr(items: list[dict]) -> dict:
    keys = [
        "error_count", "timeout_count", "oracle_failures", "payload_failures",
        "isolation_failures", "score_failures", "exact_order_count",
        "tie_equivalent_count", "out_of_scope_calls", "duplicate_calls",
    ]
    return {k: sum(x.get(k, 0) for x in items) for k in keys}


def dist_metrics(arr_ms: np.ndarray, corr: dict) -> dict:
    p50, p95, p99 = np.percentile(arr_ms, [50, 95, 99])
    return {
        "n": int(len(arr_ms)),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "mean_ms": float(np.mean(arr_ms)),
        "std_ms": float(np.std(arr_ms, ddof=1)) if len(arr_ms) > 1 else 0.0,
        "max_ms": float(np.max(arr_ms)),
        **corr,
    }


def main():
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    meta_by_cfg: dict[str, dict] = {}
    total_reqs = 0

    for sub in ("raw_provider", "raw_mem0_real"):
        for fp in list_json_files(OUT_DIR / sub):
            d = load_json_any(fp)
            cid = d["config_id"]
            grouped[(cid, d["variant"])].append(d)
            total_reqs += len(d["latency_ns"])
            meta_by_cfg[cid] = {
                "mode": d["mode"],
                "workload": d["workload"],
                "concurrency": d["concurrency"],
                "size": d["size"],
                "top_k": d["top_k"],
                "eligibility_pct": d["eligibility_pct"],
                "filter_mode": d["filter_mode"],
            }

    # First compute baseline C=1 throughput per (mode, workload, variant) for scaling efficiency
    c1_rps: dict[tuple[str, str, str], float] = {}
    for cid, meta in meta_by_cfg.items():
        if meta["concurrency"] != 1:
            continue
        for var in ("pr7103", "lazy"):
            runs = grouped[(cid, var)]
            if runs:
                c1_rps[(meta["mode"], meta["workload"], var)] = float(np.mean([r["throughput_rps"] for r in runs]))

    configs = {}
    comparisons = {}
    for cid in sorted(meta_by_cfg):
        meta = meta_by_cfg[cid]
        configs[cid] = {"meta": meta}
        pp_map = {}
        for var in ("pr7103", "lazy"):
            runs = sorted(grouped[(cid, var)], key=lambda x: x["run"])
            if not runs:
                continue
            per_proc = []
            all_lats = []
            corrs = []
            g0 = g1 = g2 = 0
            for r in runs:
                arr = np.asarray(r["latency_ns"], dtype=np.float64) / 1e6
                m = dist_metrics(arr, r["correctness_summary"])
                m.update(
                    {
                        "run": r["run"],
                        "wall_elapsed_s": r["wall_elapsed_s"],
                        "throughput_rps": r["throughput_rps"],
                        "cpu_cores_utilized": r["cpu_cores_utilized"],
                        "peak_rss_mb": r["peak_process_rss_kib"] / 1024.0,
                        "gc_gen0": r["gc_delta"][0]["collections"],
                        "gc_gen1": r["gc_delta"][1]["collections"],
                        "gc_gen2": r["gc_delta"][2]["collections"],
                    }
                )
                per_proc.append(m)
                all_lats.append(arr)
                corrs.append(r["correctness_summary"])
                g0 += m["gc_gen0"]
                g1 += m["gc_gen1"]
                g2 += m["gc_gen2"]
            pooled = dist_metrics(np.concatenate(all_lats), merge_corr(corrs))
            mean_rps = float(np.mean([p["throughput_rps"] for p in per_proc]))
            base1 = c1_rps.get((meta["mode"], meta["workload"], var))
            pooled.update(
                {
                    "n_processes": len(runs),
                    "throughput_rps_mean": mean_rps,
                    "throughput_rps_std": float(np.std([p["throughput_rps"] for p in per_proc], ddof=1)) if len(per_proc) > 1 else 0.0,
                    "scaling_efficiency": (mean_rps / (meta["concurrency"] * base1)) if base1 else None,
                    "speedup_vs_c1": (mean_rps / base1) if base1 else None,
                    "cpu_cores_mean": float(np.mean([p["cpu_cores_utilized"] for p in per_proc])),
                    "peak_rss_mb_max": float(max(p["peak_rss_mb"] for p in per_proc)),
                    "gc_gen0_total": g0,
                    "gc_gen1_total": g1,
                    "gc_gen2_total": g2,
                }
            )
            configs[cid][var] = {"pooled": pooled, "per_process": per_proc}
            pp_map[var] = {p["run"]: p for p in per_proc}

        if "pr7103" in pp_map and "lazy" in pp_map:
            shared = sorted(set(pp_map["pr7103"]) & set(pp_map["lazy"]))
            comparisons[cid] = {
                "throughput_ratio_c_over_b": paired_ratio_ci(
                    [pp_map["lazy"][r]["throughput_rps"] for r in shared],
                    [pp_map["pr7103"][r]["throughput_rps"] for r in shared],
                ),
                "p50_speedup_b_over_c": paired_ratio_ci(
                    [pp_map["pr7103"][r]["p50_ms"] for r in shared],
                    [pp_map["lazy"][r]["p50_ms"] for r in shared],
                ),
                "p95_speedup_b_over_c": paired_ratio_ci(
                    [pp_map["pr7103"][r]["p95_ms"] for r in shared],
                    [pp_map["lazy"][r]["p95_ms"] for r in shared],
                ),
                "p99_speedup_b_over_c": paired_ratio_ci(
                    [pp_map["pr7103"][r]["p99_ms"] for r in shared],
                    [pp_map["lazy"][r]["p99_ms"] for r in shared],
                ),
            }

    tot_corr = merge_corr([configs[c][v]["pooled"] for c in configs for v in ("pr7103", "lazy") if v in configs[c]])
    summary = {
        "phase": "phase2c-concurrent-retrieval",
        "total_measured_requests": total_reqs,
        "config_count": len(configs),
        "global_correctness": tot_corr,
        "configs": configs,
        "comparisons": comparisons,
        "statistical_notes": (
            "Paired ratios and 95% CIs use log-ratio Student-t over independent process-level "
            "summaries (N=reps processes, df=reps-1). Simultaneous requests within one process are "
            "NOT treated as independent replicates. With small N, CIs are wide descriptive bounds."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {SUMMARY_PATH} ({total_reqs} measured requests across {len(configs)} configs)")
    print(f"GLOBAL CORRECTNESS: {tot_corr}\n")
    for cid in sorted(configs):
        b = configs[cid]["pr7103"]["pooled"]
        c = configs[cid]["lazy"]["pooled"]
        tr = comparisons[cid]["throughput_ratio_c_over_b"]["geo_mean"]
        sp99 = comparisons[cid]["p99_speedup_b_over_c"]["geo_mean"]
        print(
            f"{cid:26s} | B rps={b['throughput_rps_mean']:7.1f} p50={b['p50_ms']:6.1f} p99={b['p99_ms']:6.1f} cpu={b['cpu_cores_mean']:4.2f} gc2={b['gc_gen2_total']:3d} | "
            f"C rps={c['throughput_rps_mean']:7.1f} p50={c['p50_ms']:5.1f} p99={c['p99_ms']:5.1f} cpu={c['cpu_cores_mean']:4.2f} gc2={c['gc_gen2_total']:2d} | "
            f"C/B rps={tr:5.2f}x sp99={sp99:5.2f}x"
        )


if __name__ == "__main__":
    main()
