"""Phase 2D analysis script: aggregates compressed raw open-loop archives into summary.json and environment_manifest.json."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results/phase2d"
RUNNER = REPO_ROOT / "experiments/phase2d/run_open_loop.py"
MEM0_B = Path("/tmp/phase2a-mem0-b")
MEM0_C = Path("/tmp/phase2a-mem0-c")
T_CRIT_DF4 = 2.7764451051977987


def paired_log_ratio_ci(vals_num: list[float], vals_den: list[float]) -> dict | None:
    if len(vals_num) != len(vals_den) or len(vals_num) < 2:
        return None
    if any(v is None or v <= 0 for v in vals_num) or any(v is None or v <= 0 for v in vals_den):
        return None
    logs = [math.log(a / b) for a, b in zip(vals_num, vals_den)]
    n = len(logs)
    mean_l = statistics.mean(logs)
    sd_l = statistics.stdev(logs)
    se = sd_l / math.sqrt(n)
    t_crit = T_CRIT_DF4 if n == 5 else 2.7764451051977987
    return {
        "n_pairs": n,
        "geo_mean": math.exp(mean_l),
        "ci95_low": math.exp(mean_l - t_crit * se),
        "ci95_high": math.exp(mean_l + t_crit * se),
        "min_ratio": min(a / b for a, b in zip(vals_num, vals_den)),
        "max_ratio": max(a / b for a, b in zip(vals_num, vals_den)),
    }


def pct(arr: list[float], q: float) -> float | None:
    if not arr:
        return None
    return float(np.percentile(np.asarray(arr, dtype=np.float64), q))


def eval_sustainable(run_rows: list[dict], qcap: int, deadline_s: float) -> dict:
    rej_med = statistics.median(r["reject_rate"] for r in run_rows)
    to_med = statistics.median(r["timeout_rate"] for r in run_rows)
    unf_med = statistics.median(r["unfinished_rate"] for r in run_rows)
    comp_med = statistics.median(r["completion_ratio"] for r in run_rows)
    qend_med = statistics.median(r["end_window_qlen"] for r in run_rows)
    slope_med = statistics.median(r["growth_slope_rps"] for r in run_rows)
    r99_vals = [r["resp_all_p99_ms"] for r in run_rows if r["resp_all_p99_ms"] is not None]
    r99_med = statistics.median(r99_vals) if r99_vals else float("inf")

    c_rej = rej_med <= 0.01
    c_to = to_med <= 0.01
    c_unf = unf_med == 0.0
    c_comp = comp_med >= 0.99
    c_q = qend_med <= max(2.0, 0.25 * qcap) and slope_med <= 1.0
    c_lat = r99_med <= deadline_s * 1000.0
    return {
        "sustainable": bool(c_rej and c_to and c_unf and c_comp and c_q and c_lat),
        "checks": {
            "reject_le_1pct": bool(c_rej),
            "timeout_le_1pct": bool(c_to),
            "unfinished_eq_0": bool(c_unf),
            "completion_ge_99pct": bool(c_comp),
            "queue_stable": bool(c_q),
            "p99_le_deadline": bool(c_lat),
        },
        "medians": {
            "reject_rate": rej_med,
            "timeout_rate": to_med,
            "unfinished_rate": unf_med,
            "completion_ratio": comp_med,
            "end_window_qlen": qend_med,
            "growth_slope_rps": slope_med,
            "resp_all_p99_ms": None if math.isinf(r99_med) else r99_med,
        },
    }


def main():
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"pr7103": [], "lazy": []})
    manifest_entries = []
    global_counts = {
        "offered": 0, "admitted": 0, "rejected": 0, "completed_ok": 0,
        "timeout_exec": 0, "timeout_queue": 0, "error": 0, "unfinished": 0,
    }
    global_correctness = {
        "oracle_failures": 0, "payload_failures": 0, "isolation_failures": 0,
        "score_failures": 0, "exact_order_count": 0, "tie_equivalent_count": 0,
        "out_of_scope_calls": 0, "duplicate_calls": 0,
    }
    total_raw_bytes = 0
    total_gz_bytes = 0

    for sub in ("raw_provider", "raw_mem0_real"):
        d = RESULTS_DIR / sub
        if not d.exists():
            continue
        for fp in sorted(d.glob("*.json.gz")):
            gz_bytes = fp.read_bytes()
            raw_bytes = gzip.decompress(gz_bytes)
            total_gz_bytes += len(gz_bytes)
            total_raw_bytes += len(raw_bytes)
            manifest_entries.append({
                "path": str(fp.relative_to(REPO_ROOT)),
                "uncompressed_bytes": len(raw_bytes),
                "uncompressed_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "compressed_bytes": len(gz_bytes),
                "compressed_sha256": hashlib.sha256(gz_bytes).hexdigest(),
                "compression": "gzip-9 (mtime=0, lossless)",
            })
            rec = json.loads(raw_bytes)
            cid = rec["config_id"]
            var = rec["variant"]
            grouped[cid][var].append(rec)

            for k in global_counts:
                global_counts[k] += rec["counts"][k]
            for k in global_correctness:
                global_correctness[k] += rec["correctness_summary"][k]

    configs_out = {}
    comparisons_out = {}
    series_map: dict[tuple[str, str, str, int], dict[str, list[dict]]] = defaultdict(lambda: {"pr7103": [], "lazy": []})

    for cid in sorted(grouped):
        variants_data = grouped[cid]
        sample = (variants_data["pr7103"] or variants_data["lazy"])[0]
        meta = {
            "mode": sample["mode"],
            "workload": sample["workload"],
            "pattern": sample["pattern"],
            "workers": sample["workers"],
            "offered_rate_rps": sample["offered_rate_rps"],
            "queue_capacity": sample["queue_capacity"],
            "deadline_s": sample["deadline_s"],
            "duration_s": sample["duration_s"],
            "drain_s": sample["drain_s"],
        }
        entry = {"meta": meta}
        for var in ("pr7103", "lazy"):
            recs = sorted(variants_data[var], key=lambda x: x["run"])
            if not recs:
                continue
            per_proc = []
            pool_gd, pool_q, pool_svc, pool_resp, pool_sresp = [], [], [], [], []
            for r in recs:
                c = r["counts"]
                off = max(1, c["offered"])
                per_proc.append({
                    "run": r["run"],
                    "offered": c["offered"],
                    "admitted": c["admitted"],
                    "rejected": c["rejected"],
                    "completed_ok": c["completed_ok"],
                    "timeout_exec": c["timeout_exec"],
                    "timeout_queue": c["timeout_queue"],
                    "error": c["error"],
                    "unfinished": c["unfinished"],
                    "reject_rate": c["rejected"] / off,
                    "timeout_rate": (c["timeout_exec"] + c["timeout_queue"]) / off,
                    "unfinished_rate": c["unfinished"] / off,
                    "completion_ratio": c["completed_ok"] / off,
                    "actual_generated_rps": r["actual_generated_rps"],
                    "completed_ok_window_rps": r["completed_ok_window_rps"],
                    "completed_all_window_rps": r["completed_all_window_rps"],
                    "cpu_cores_utilized": r["cpu_cores_utilized"],
                    "peak_rss_mb": r["peak_process_rss_kib"] / 1024.0,
                    "gc_gen0": r["gc_delta"][0]["collections"],
                    "gc_gen1": r["gc_delta"][1]["collections"],
                    "gc_gen2": r["gc_delta"][2]["collections"],
                    "max_qlen": r["queue_stats"]["max_qlen"],
                    "mean_qlen": r["queue_stats"]["mean_qlen"],
                    "end_window_qlen": r["queue_stats"]["end_window_qlen"],
                    "growth_slope_rps": r["queue_stats"]["growth_slope_rps"],
                    "gen_delay_p99_ms": r["latency_ms"]["gen_delay"]["p99"],
                    "queue_all_p50_ms": r["latency_ms"]["queue_all"]["p50"],
                    "queue_all_p95_ms": r["latency_ms"]["queue_all"]["p95"],
                    "queue_all_p99_ms": r["latency_ms"]["queue_all"]["p99"],
                    "service_all_p50_ms": r["latency_ms"]["service_all"]["p50"],
                    "service_all_p95_ms": r["latency_ms"]["service_all"]["p95"],
                    "service_all_p99_ms": r["latency_ms"]["service_all"]["p99"],
                    "resp_all_p50_ms": r["latency_ms"]["response_all"]["p50"],
                    "resp_all_p95_ms": r["latency_ms"]["response_all"]["p95"],
                    "resp_all_p99_ms": r["latency_ms"]["response_all"]["p99"],
                    "sched_resp_p99_ms": r["latency_ms"]["sched_to_response_all"]["p99"],
                })
                # Reconstruct pooled arrays from columnar ns table
                rt = r["requests"]
                for st, s_ns, a_ns, q_ns, sv_ns in zip(
                    rt["status"], rt["sched_ns"], rt["arr_ns"], rt["q_ns"], rt["svc_ns"]
                ):
                    pool_gd.append((a_ns - s_ns) / 1e6)
                    if st in ("completed_ok", "timeout_exec"):
                        qm = q_ns / 1e6
                        sm = sv_ns / 1e6
                        pool_q.append(qm)
                        pool_svc.append(sm)
                        pool_resp.append(qm + sm)
                        pool_sresp.append((a_ns - s_ns) / 1e6 + qm + sm)
                    elif st == "timeout_queue" and q_ns is not None:
                        pool_q.append(q_ns / 1e6)

            sust = eval_sustainable(per_proc, meta["queue_capacity"], meta["deadline_s"])
            pooled = {
                "gen_delay_ms": {"p50": pct(pool_gd, 50), "p95": pct(pool_gd, 95), "p99": pct(pool_gd, 99)},
                "queue_all_ms": {"p50": pct(pool_q, 50), "p95": pct(pool_q, 95), "p99": pct(pool_q, 99)},
                "service_all_ms": {"p50": pct(pool_svc, 50), "p95": pct(pool_svc, 95), "p99": pct(pool_svc, 99)},
                "response_all_ms": {"p50": pct(pool_resp, 50), "p95": pct(pool_resp, 95), "p99": pct(pool_resp, 99)},
                "sched_to_response_all_ms": {"p50": pct(pool_sresp, 50), "p95": pct(pool_sresp, 95), "p99": pct(pool_sresp, 99)},
            }
            # Mean queue-depth timeseries across runs (binned onto shared grid from run1)
            rep_run1 = recs[0]
            totals = {
                "offered": sum(p["offered"] for p in per_proc),
                "admitted": sum(p["admitted"] for p in per_proc),
                "rejected": sum(p["rejected"] for p in per_proc),
                "completed_ok": sum(p["completed_ok"] for p in per_proc),
                "timeout_exec": sum(p["timeout_exec"] for p in per_proc),
                "timeout_queue": sum(p["timeout_queue"] for p in per_proc),
                "error": sum(p["error"] for p in per_proc),
                "unfinished": sum(p["unfinished"] for p in per_proc),
                "gc_gen0": sum(p["gc_gen0"] for p in per_proc),
                "gc_gen1": sum(p["gc_gen1"] for p in per_proc),
                "gc_gen2": sum(p["gc_gen2"] for p in per_proc),
            }
            means = {
                "actual_generated_rps": statistics.mean(p["actual_generated_rps"] for p in per_proc),
                "completed_ok_window_rps": statistics.mean(p["completed_ok_window_rps"] for p in per_proc),
                "completed_all_window_rps": statistics.mean(p["completed_all_window_rps"] for p in per_proc),
                "cpu_cores_utilized": statistics.mean(p["cpu_cores_utilized"] for p in per_proc),
                "peak_rss_mb_max": max(p["peak_rss_mb"] for p in per_proc),
                "reject_rate": totals["rejected"] / max(1, totals["offered"]),
                "timeout_rate": (totals["timeout_exec"] + totals["timeout_queue"]) / max(1, totals["offered"]),
                "completion_ratio": totals["completed_ok"] / max(1, totals["offered"]),
                "end_window_qlen": statistics.mean(p["end_window_qlen"] for p in per_proc),
                "max_qlen": max(p["max_qlen"] for p in per_proc),
                "growth_slope_rps": statistics.mean(p["growth_slope_rps"] for p in per_proc),
            }
            entry[var] = {
                "totals": totals,
                "means": means,
                "pooled": pooled,
                "sustainability": sust,
                "per_process": per_proc,
                "sample_queue_timeseries": rep_run1["queue_timeseries"],
            }
            skey = (meta["mode"], meta["workload"], meta["pattern"], meta["workers"])
            series_map[skey][var].append({
                "rate": meta["offered_rate_rps"],
                "sustainable": sust["sustainable"],
                "completed_ok_window_rps": means["completed_ok_window_rps"],
                "reject_rate": means["reject_rate"],
                "timeout_rate": means["timeout_rate"],
                "resp_p99_ms": pooled["response_all_ms"]["p99"],
            })

        configs_out[cid] = entry
        if "pr7103" in entry and "lazy" in entry:
            bp = sorted(entry["pr7103"]["per_process"], key=lambda x: x["run"])
            lp = sorted(entry["lazy"]["per_process"], key=lambda x: x["run"])
            comparisons_out[cid] = {
                "completed_ok_rps_c_over_b": paired_log_ratio_ci(
                    [r["completed_ok_window_rps"] for r in lp],
                    [r["completed_ok_window_rps"] for r in bp],
                ),
                "resp_p50_speedup_b_over_c": paired_log_ratio_ci(
                    [r["resp_all_p50_ms"] for r in bp],
                    [r["resp_all_p50_ms"] for r in lp],
                ),
                "resp_p95_speedup_b_over_c": paired_log_ratio_ci(
                    [r["resp_all_p95_ms"] for r in bp],
                    [r["resp_all_p95_ms"] for r in lp],
                ),
                "resp_p99_speedup_b_over_c": paired_log_ratio_ci(
                    [r["resp_all_p99_ms"] for r in bp],
                    [r["resp_all_p99_ms"] for r in lp],
                ),
            }

    # Derive sustainable capacity & saturation bracket per series
    capacity_summary = {}
    for (mode, wl, pat, workers), d in sorted(series_map.items()):
        skey = f"{mode}-{wl}-{pat}-w{workers}"
        cap = {}
        for var in ("pr7103", "lazy"):
            pts = sorted(d[var], key=lambda x: x["rate"])
            sust_pts = [p for p in pts if p["sustainable"]]
            unsust_pts = [p for p in pts if not p["sustainable"]]
            max_sust_rate = max((p["rate"] for p in sust_pts), default=0.0)
            first_unsust = min((p["rate"] for p in unsust_pts if p["rate"] > max_sust_rate), default=None)
            peak_obs_rps = max((p["completed_ok_window_rps"] for p in pts), default=0.0)
            cap[var] = {
                "max_sustainable_offered_rps": max_sust_rate,
                "first_unsustainable_offered_rps": first_unsust,
                "peak_observed_completed_ok_rps": peak_obs_rps,
                "points": pts,
            }
        b_s = cap["pr7103"]["max_sustainable_offered_rps"]
        c_s = cap["lazy"]["max_sustainable_offered_rps"]
        cap["sustainable_ratio_c_over_b_lower_bound"] = (c_s / b_s) if b_s > 0 else None
        b_pk = cap["pr7103"]["peak_observed_completed_ok_rps"]
        c_pk = cap["lazy"]["peak_observed_completed_ok_rps"]
        cap["peak_completed_ratio_c_over_b"] = (c_pk / b_pk) if b_pk > 0 else None
        capacity_summary[skey] = cap

    summary = {
        "phase": "phase2d-open-loop-queueing",
        "config_count": len(configs_out),
        "raw_file_count": len(manifest_entries),
        "global_counts": global_counts,
        "global_correctness": global_correctness,
        "sustainability_criteria": {
            "reject_rate_max": 0.01,
            "timeout_rate_max": 0.01,
            "unfinished_rate_max": 0.0,
            "completion_ratio_min": 0.99,
            "end_window_qlen_max": "max(2, 0.25 * queue_capacity)",
            "growth_slope_rps_max": 1.0,
            "p99_response_ms_max": "deadline_s * 1000 (1000 ms provider, 1500 ms mem0-real)",
            "aggregation": "median across N=5 independent paired process repetitions",
        },
        "capacity_summary": capacity_summary,
        "comparisons": comparisons_out,
        "configs": configs_out,
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    manifest = {
        "phase": "phase2d-open-loop-queueing",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_phase2c_commit": "882c96e",
        "branch": subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip(),
        "pinned_mem0_commit": subprocess.check_output(["git", "-C", str(MEM0_B), "rev-parse", "HEAD"], text=True).strip(),
        "source_b_sha256": hashlib.sha256((MEM0_B / "mem0/vector_stores/faiss.py").read_bytes()).hexdigest(),
        "source_c_sha256": hashlib.sha256((MEM0_C / "mem0/vector_stores/faiss.py").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "threads": {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "torch_threads": 1},
        "archive_totals": {
            "raw_file_count": len(manifest_entries),
            "uncompressed_bytes": total_raw_bytes,
            "compressed_bytes": total_gz_bytes,
        },
        "raw_files": manifest_entries,
        "compression_note": "Deterministic gzip-9 (mtime=0, lossless) per raw run JSON with dual SHA-256 verification.",
    }
    (RESULTS_DIR / "environment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(
        f"ANALYZED {len(manifest_entries)} files across {len(configs_out)} configs | "
        f"offered={global_counts['offered']} ok={global_counts['completed_ok']} "
        f"rej={global_counts['rejected']} to_q={global_counts['timeout_queue']} to_e={global_counts['timeout_exec']} "
        f"err={global_counts['error']} unf={global_counts['unfinished']} | "
        f"of={global_correctness['oracle_failures']} pf={global_correctness['payload_failures']} "
        f"iso={global_correctness['isolation_failures']} | "
        f"archives: {total_raw_bytes/1e6:.2f} MB -> {total_gz_bytes/1e6:.2f} MB"
    )
    print("\n=== SUSTAINABLE CAPACITY SUMMARY ===")
    for skey, cap in sorted(capacity_summary.items()):
        b = cap["pr7103"]
        c = cap["lazy"]
        print(
            f"{skey:34s} | B sust={b['max_sustainable_offered_rps']:6.0f} (next unsust={b['first_unsustainable_offered_rps']}, pk={b['peak_observed_completed_ok_rps']:6.1f}) "
            f"| C sust={c['max_sustainable_offered_rps']:6.0f} (next unsust={c['first_unsustainable_offered_rps']}, pk={c['peak_observed_completed_ok_rps']:6.1f}) "
            f"| sust ratio={cap['sustainable_ratio_c_over_b_lower_bound']} peak ratio={cap['peak_completed_ratio_c_over_b']}"
        )


if __name__ == "__main__":
    main()
