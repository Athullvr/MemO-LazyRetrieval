"""Phase 2B statistical analysis respecting process-level dependence."""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "results/phase2b"
SUMMARY_PATH = OUT_DIR / "summary.json"
PROBES_PATH = OUT_DIR / "probes.json"

T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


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


def dist_metrics(lat_ms: np.ndarray, corr: dict) -> dict:
    p25, p50, p75, p90, p95, p99 = np.percentile(lat_ms, [25, 50, 75, 90, 95, 99])
    mean = float(np.mean(lat_ms))
    return {
        "n": int(len(lat_ms)),
        "p50_ms": float(p50),
        "p90_ms": float(p90),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "mean_ms": mean,
        "std_ms": float(np.std(lat_ms, ddof=1)) if len(lat_ms) > 1 else 0.0,
        "iqr_ms": float(p75 - p25),
        "max_ms": float(np.max(lat_ms)),
        "p99_to_p50_ratio": float(p99 / p50) if p50 > 0 else None,
        "sequential_service_rate_rps": float(1000.0 / mean) if mean > 0 else None,
        **corr,
    }


def merge_corr(items: list[dict]) -> dict:
    keys = [
        "error_count", "timeout_count", "oracle_failures", "payload_failures",
        "score_failures", "exact_order_count", "tie_equivalent_count",
        "out_of_scope_calls", "duplicate_calls",
    ]
    return {k: sum(x.get(k, 0) for x in items) for k in keys}


def paired_ratio_ci(b_vals: list[float], c_vals: list[float]) -> dict:
    ratios = [b / c for b, c in zip(b_vals, c_vals) if b > 0 and c > 0]
    if len(ratios) < 2:
        return {"n_pairs": len(ratios), "geo_mean_speedup": None, "ci95_low": None, "ci95_high": None}
    logs = [math.log(r) for r in ratios]
    ml = float(np.mean(logs))
    sd = float(np.std(logs, ddof=1))
    tc = T_CRIT_95.get(len(ratios) - 1, 1.96)
    half = tc * sd / math.sqrt(len(ratios))
    return {
        "n_pairs": len(ratios),
        "geo_mean_speedup": math.exp(ml),
        "ci95_low": math.exp(ml - half),
        "ci95_high": math.exp(ml + half),
        "min_process_speedup": min(ratios),
        "max_process_speedup": max(ratios),
    }


def paired_diff_ci(b_vals: list[float], c_vals: list[float]) -> dict:
    diffs = [b - c for b, c in zip(b_vals, c_vals)]
    if len(diffs) < 2:
        return {"n_pairs": len(diffs), "mean_diff_ms": None, "ci95_low": None, "ci95_high": None}
    md = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    tc = T_CRIT_95.get(len(diffs) - 1, 1.96)
    half = tc * sd / math.sqrt(len(diffs))
    return {"n_pairs": len(diffs), "mean_diff_ms": md, "ci95_low": md - half, "ci95_high": md + half}


def main():
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    meta_by_cfg: dict[str, dict] = {}
    total_calls = 0

    for sub in ("raw_screening", "raw_stage_d"):
        for fp in list_json_files(OUT_DIR / sub):
            d = load_json_any(fp)
            cid = d["config_id"]
            grouped[(cid, d["variant"])].append(d)
            total_calls += len(d["latency_ns"])
            meta_by_cfg[cid] = {
                "stage": d["stage"],
                "mode": d["mode"],
                "size": d["size"],
                "eligibility_pct": d["eligibility_pct"],
                "eligible_count": d["eligible_count"],
                "layout": d["layout"],
                "filter_mode": d["filter_mode"],
                "top_k": d["top_k"],
                "payload_mode": d["payload_mode"],
                "payload_bytes": d["payload_bytes"],
                "payload_keys": d["payload_keys"],
                "nested_bytes": d["nested_bytes"],
                "returned_count_min": d["returned_count_min"],
                "returned_count_max": d["returned_count_max"],
            }

    probes_map: dict[tuple[str, str], dict] = {}
    if PROBES_PATH.exists():
        for pr in json.loads(PROBES_PATH.read_text())["probes"]:
            probes_map[(pr["config_id"], pr["variant"])] = pr

    configs = {}
    comparisons = {}
    for cid in sorted(meta_by_cfg):
        configs[cid] = {"meta": meta_by_cfg[cid]}
        per_proc_by_var = {}
        for var in ("pr7103", "lazy"):
            runs = sorted(grouped[(cid, var)], key=lambda x: x["run"])
            if not runs:
                continue
            per_proc = []
            pooled_lats = []
            corrs = []
            g0 = g1 = g2 = 0
            for r in runs:
                arr = np.asarray(r["latency_ns"], dtype=np.float64) / 1e6
                m = dist_metrics(arr, r["correctness_summary"])
                m["run"] = r["run"]
                m["gc_gen0"] = r["gc_delta"][0]["collections"]
                m["gc_gen1"] = r["gc_delta"][1]["collections"]
                m["gc_gen2"] = r["gc_delta"][2]["collections"]
                m["peak_rss_kib"] = r["peak_process_rss_kib"]
                per_proc.append(m)
                pooled_lats.append(arr)
                corrs.append(r["correctness_summary"])
                g0 += m["gc_gen0"]
                g1 += m["gc_gen1"]
                g2 += m["gc_gen2"]
            pooled = dist_metrics(np.concatenate(pooled_lats), merge_corr(corrs))
            pooled.update({"n_processes": len(runs), "gc_gen0_total": g0, "gc_gen1_total": g1, "gc_gen2_total": g2})
            configs[cid][var] = {
                "pooled": pooled,
                "per_process": per_proc,
                "probe": probes_map.get((cid, var)),
            }
            per_proc_by_var[var] = {x["run"]: x for x in per_proc}

        if "pr7103" in per_proc_by_var and "lazy" in per_proc_by_var:
            shared = sorted(set(per_proc_by_var["pr7103"]) & set(per_proc_by_var["lazy"]))
            comp = {}
            for m in ("p50_ms", "p90_ms", "p95_ms", "p99_ms", "mean_ms"):
                bv = [per_proc_by_var["pr7103"][r][m] for r in shared]
                cv = [per_proc_by_var["lazy"][r][m] for r in shared]
                pb = configs[cid]["pr7103"]["pooled"][m]
                pc = configs[cid]["lazy"]["pooled"][m]
                comp[m] = {
                    "pooled_ratio_descriptive": pb / pc if pc > 0 else None,
                    "paired_speedup": paired_ratio_ci(bv, cv),
                    "paired_diff_ms": paired_diff_ci(bv, cv),
                }
            comparisons[cid] = comp

    # Global correctness totals
    tot_corr = merge_corr([configs[c][v]["pooled"] for c in configs for v in ("pr7103", "lazy") if v in configs[c]])

    summary = {
        "phase": "phase2b-performance-boundaries",
        "total_measured_requests": total_calls,
        "config_count": len(configs),
        "global_correctness": tot_corr,
        "configs": configs,
        "comparisons": comparisons,
        "statistical_notes": (
            "Paired speedup estimates and 95% CIs use log-ratio Student-t over N=5 independent "
            "process-level summaries (df=4, t_crit=2.776), keeping repeated requests within one process "
            "from being treated as independent. Pooled ratios are descriptive only. With N=5 pairs, "
            "statistical power is limited and no multiplicity adjustment is applied."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {SUMMARY_PATH} ({total_calls} calls across {len(configs)} configs)")
    print(f"GLOBAL CORRECTNESS: {tot_corr}\n")
    for cid in sorted(configs):
        b = configs[cid]["pr7103"]["pooled"]
        c = configs[cid]["lazy"]["pooled"]
        sp50 = comparisons[cid]["p50_ms"]["paired_speedup"]["geo_mean_speedup"]
        sp95 = comparisons[cid]["p95_ms"]["paired_speedup"]["geo_mean_speedup"]
        sp99 = comparisons[cid]["p99_ms"]["paired_speedup"]["geo_mean_speedup"]
        print(
            f"{cid:30s} | B p50={b['p50_ms']:6.2f} p95={b['p95_ms']:6.2f} p99={b['p99_ms']:6.2f} gc2={b['gc_gen2_total']:4d} | "
            f"C p50={c['p50_ms']:6.2f} p95={c['p95_ms']:6.2f} p99={c['p99_ms']:6.2f} gc2={c['gc_gen2_total']:3d} | "
            f"sp50={sp50:5.2f}x sp95={sp95:5.2f}x sp99={sp99:5.2f}x"
        )


if __name__ == "__main__":
    main()
