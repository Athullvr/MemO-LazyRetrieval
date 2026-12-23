"""Validate and aggregate the raw Phase 1C-G independent-process runs."""
import argparse
import json
import statistics
from pathlib import Path


ROOT = Path("results/phase1c")


def quantile(values, percentile):
    values = sorted(values)
    position = (len(values) - 1) * percentile / 100
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def summarize(files):
    if len(files) != 3:
        raise ValueError(f"expected three independent process files, got {len(files)}")
    docs = [json.loads(path.read_text()) for path in sorted(files)]
    calls = [call for doc in docs for call in doc["calls"]]
    if len(calls) != 300:
        raise ValueError(f"expected 300 timed calls, got {len(calls)}")
    failures = [call for call in calls if not call["oracle_correct"] or
                call["out_of_scope"] or call["duplicate_count"]]
    if failures:
        raise AssertionError(f"correctness failure: {files[0]} ({len(failures)} calls)")
    latencies = [call["latency_ns"] for call in calls]
    runs = [statistics.median(call["latency_ns"] for call in doc["calls"]) / 1e6
            for doc in docs]
    outliers = []
    for doc in docs:
        run_median = statistics.median(call["latency_ns"] for call in doc["calls"])
        embedding_by_call = doc["query_embedding_latencies_ns"]
        for call in doc["calls"]:
            if call["latency_ns"] > 3 * run_median:
                outliers.append({
                    "run": doc["run"], "call": call["call"], "query_id": call["query_id"],
                    "latency_ms": call["latency_ns"] / 1e6,
                    "embedding_ms": (embedding_by_call[call["call"]] / 1e6
                                     if embedding_by_call else None),
                })
    embeddings = [value for doc in docs for value in doc["query_embedding_latencies_ns"]]
    return {
        "process_runs": len(docs), "timed_calls": len(calls),
        "warmup_calls_per_process": docs[0]["warmup_calls"],
        "mean_ms": statistics.mean(latencies) / 1e6,
        "p50_ms": quantile(latencies, 50) / 1e6,
        "p95_ms": quantile(latencies, 95) / 1e6,
        "p99_ms": quantile(latencies, 99) / 1e6,
        "max_latency_ms": max(latencies) / 1e6,
        "outliers_over_3x_process_p50": outliers,
        "sequential_service_rate_qps": 1e9 / statistics.mean(latencies),
        "per_process_p50_ms": runs,
        "per_process_p50_min_ms": min(runs),
        "per_process_p50_max_ms": max(runs),
        "query_embedding_p50_ms": quantile(embeddings, 50) / 1e6 if embeddings else None,
        "query_embedding_p95_ms": quantile(embeddings, 95) / 1e6 if embeddings else None,
        "model_load_median_s_excluded": statistics.median(
            doc["model"]["model_load_ns_excluded"] for doc in docs
            if doc["model"]["model_load_ns_excluded"] is not None) / 1e9 if
            any(doc["model"]["model_load_ns_excluded"] is not None for doc in docs) else None,
        "index_init_median_ms": statistics.median(doc["backend_init_ns_excluded"] for doc in docs) / 1e6,
        "index_insert_median_ms": statistics.median(doc["index_insert_ns_excluded"] for doc in docs) / 1e6,
        "memory_object_init_median_ms": statistics.median(
            doc["memory_object_init_ns_excluded"] for doc in docs
            if doc["memory_object_init_ns_excluded"] is not None) / 1e6 if
            any(doc["memory_object_init_ns_excluded"] is not None for doc in docs) else None,
        "rss_delta_after_index_median_mib": statistics.median(
            doc["rss_after_index_insert_kib"] - doc["rss_before_backend_init_kib"] for doc in docs) / 1024,
        "peak_process_rss_median_mib": statistics.median(
            doc["peak_process_rss_kib"] for doc in docs) / 1024,
        "exact_order_call_count": sum(call["exact_order"] for call in calls),
        "boundary_tie_equivalent_call_count": sum(call["tie_equivalent"] for call in calls),
        "out_of_scope_count": sum(call["out_of_scope"] for call in calls),
        "duplicate_result_count": sum(call["duplicate_count"] for call in calls),
        "max_provider_score_delta": max(
            (call["vector_score_max_abs_delta"] or 0.0 for call in calls), default=0.0),
        "source_sha256": docs[0]["source_sha256"],
        "dataset_embedding_manifest_sha256": docs[0]["artifact_manifest_sha256"],
        "correctness_pass": True,
        "p99_note": "300 repeated calls pooled across only three processes; descriptive, not a stable tail guarantee",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "1cg2-summary.json"))
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)

    groups = {}
    for pattern in ("1cg2-provider-*.json", "1cg2-mem0-cached-*.json", "1cg2-mem0-real-*.json"):
        for path in sorted(ROOT.glob(pattern)):
            doc = json.loads(path.read_text())
            key = (doc["mode"], doc["size"], doc.get("filter_mode", "scope"),
                   doc["layout"], doc["variant"])
            groups.setdefault(key, []).append(path)

    summary_groups = {}
    for key, files in sorted(groups.items()):
        mode, size, filter_mode, layout, variant = key
        summary_groups["/".join(map(str, key))] = summarize(files)

    for mode in ("provider", "mem0-cached", "mem0-real"):
        sizes = (1000, 10000)
        layouts = ("natural", "adversarial") if mode != "provider" else (
            ("natural", "adversarial", "unfiltered"))
        for size in sizes:
            for layout in layouts:
                filt = "none" if layout == "unfiltered" else "scope"
                bkey = f"{mode}/{size}/{filt}/{('natural' if layout == 'unfiltered' else layout)}/pr7103"
                ckey = f"{mode}/{size}/{filt}/{('natural' if layout == 'unfiltered' else layout)}/lazy"
                b = summary_groups[bkey]
                c = summary_groups[ckey]
                def pair_files(short):
                    file_layout = "unfiltered" if layout == "unfiltered" else layout
                    return [ROOT / f"1cg2-{mode}-{size}-{file_layout}-{short}-run{run}.json"
                            for run in (1, 2, 3)]
                b_files = pair_files("b")
                c_files = pair_files("c")
                ordered_id_differences = 0
                set_differences = 0
                score_max_abs_delta = 0.0
                score_pairs = 0
                for b_file, c_file in zip(b_files, c_files):
                    bd = json.loads(b_file.read_text())
                    cd = json.loads(c_file.read_text())
                    b_calls = {call["call"]: call for call in bd["calls"]}
                    c_calls = {call["call"]: call for call in cd["calls"]}
                    if b_calls.keys() != c_calls.keys():
                        raise AssertionError(f"call schedule mismatch: {b_file}, {c_file}")
                    for call_id in b_calls:
                        left = b_calls[call_id]["ids"]
                        right = c_calls[call_id]["ids"]
                        ordered_id_differences += left != right
                        set_differences += set(left) != set(right)
                        for left_score, right_score in zip(b_calls[call_id]["scores"],
                                                           c_calls[call_id]["scores"]):
                            score_max_abs_delta = max(score_max_abs_delta,
                                                      abs(left_score - right_score))
                            score_pairs += 1
                b["paired_ordered_id_differences_vs_lazy"] = ordered_id_differences
                c["paired_ordered_id_differences_vs_pr7103"] = ordered_id_differences
                b["paired_id_set_differences_vs_lazy"] = set_differences
                c["paired_id_set_differences_vs_pr7103"] = set_differences
                b["paired_score_max_abs_delta_vs_lazy"] = score_max_abs_delta
                c["paired_score_max_abs_delta_vs_pr7103"] = score_max_abs_delta
                b["paired_score_pairs"] = score_pairs
                c["paired_score_pairs"] = score_pairs
                b["p50_speedup_lazy_over_pr7103"] = b["p50_ms"] / c["p50_ms"]
                b["p50_ms_saved_by_lazy"] = b["p50_ms"] - c["p50_ms"]
                b["p95_speedup_lazy_over_pr7103"] = b["p95_ms"] / c["p95_ms"]
                b["mean_speedup_lazy_over_pr7103"] = b["mean_ms"] / c["mean_ms"]

    for size in (1000, 10000):
        for layout in ("natural", "adversarial"):
            for variant, short in (("pr7103", "b"), ("lazy", "c")):
                path = ROOT / f"1cg-allocation-{size}-{layout}-{short}.json"
                doc = json.loads(path.read_text())
                if not doc["correct"] or doc["accepted_results"] != 10:
                    raise AssertionError(f"allocation result failed exact oracle: {path}")
                summary_groups[f"allocation/{size}/{layout}/{variant}"] = {
                    key: doc[key] for key in (
                        "faiss_candidates_returned", "payloads_inspected",
                        "payloads_copied_and_outputdata_constructed", "accepted_results",
                        "tracemalloc_peak_bytes_above_start", "rss_before_kib", "rss_after_kib",
                        "peak_process_rss_kib", "source_sha256")
                }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"phase": "1cg-summary-v1", "groups": summary_groups}, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
