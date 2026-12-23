"""Count filtered result materialization on the realistic cached workload."""
import argparse
import hashlib
import importlib.util
import json
import os
import resource
import socket
import tempfile
import time
import tracemalloc
from pathlib import Path
from unittest.mock import patch

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "phase1cg", Path(__file__).with_name("1cg_realistic.py"))
workload = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(workload)


def deny_network(*_args, **_kwargs):
    raise RuntimeError("network disabled in allocation pass")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, choices=(1000, 10000), required=True)
    parser.add_argument("--layout", choices=("natural", "adversarial"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)

    manifest, records, vectors, qvectors, masks = workload.load_artifacts(args.size)
    target = masks[args.layout]
    payloads = workload.make_payloads(records, target)
    ids = [r["id"] for r in records]
    result = {"phase": "1cg-allocation-v1", "size": args.size,
              "layout": args.layout, "eligible_count": int(target.sum()),
              "query_id": 0, "source_manifest_sha256": hashlib.sha256(
                  Path("results/phase1c/1cg-provenance.json").read_bytes()).hexdigest()}

    with tempfile.TemporaryDirectory(prefix="1cg-alloc-", dir="/tmp") as tmp, \
            patch.object(socket.socket, "connect", deny_network), \
            patch.object(socket.socket, "connect_ex", deny_network):
        from mem0.vector_stores import faiss as faiss_module
        from mem0.vector_stores.faiss import FAISS
        store = FAISS(collection_name="1cg-alloc", path=str(Path(tmp) / "index"),
                      distance_strategy="cosine", embedding_model_dims=384)
        store.insert(vectors.tolist(), payloads, ids)
        counters = {"outputs_constructed": 0, "predicates_evaluated": 0}
        original_output_data = faiss_module.OutputData
        original_apply = store._apply_filters

        def counted_output(*pos, **kwargs):
            counters["outputs_constructed"] += 1
            return original_output_data(*pos, **kwargs)

        def counted_filter(payload, filters):
            counters["predicates_evaluated"] += 1
            return original_apply(payload, filters)

        faiss_module.OutputData = counted_output
        store._apply_filters = counted_filter
        query = qvectors[0].tolist()
        filters = {"user_id": "target"}
        for qi in range(5):
            store.search(workload.QUERY_TEXTS[qi], query, top_k=10, filters=filters)
        counters.update(outputs_constructed=0, predicates_evaluated=0)
        tracemalloc.start()
        trace_baseline_bytes, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        rss_before = workload.rss_kib()
        t0 = time.perf_counter_ns()
        hits = store.search(workload.QUERY_TEXTS[0], query, top_k=10, filters=filters)
        elapsed_ns = time.perf_counter_ns() - t0
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        rss_after = workload.rss_kib()
        tracemalloc.stop()
        faiss_module.OutputData = original_output_data
        expected = workload.exact_expected(vectors, qvectors[:1], target)[0]
        expected_ids = [ids[i] for i in expected[0]]
        got_ids = [str(x.id) for x in hits]
        if not workload.matches_exact_with_boundary_ties(
                got_ids, expected[0], expected[1], ids, vectors, qvectors[0], target):
            raise AssertionError("allocation pass result differs from exact filtered oracle")
        result.update({
            "variant": "lazy" if b"# Preserve PR #7103's full-index candidate ranking" in
                       Path(faiss_module.__file__).read_bytes() else "pr7103",
            "source_sha256": hashlib.sha256(Path(faiss_module.__file__).read_bytes()).hexdigest(),
            "faiss_candidates_returned": int(store.index.ntotal),
            "payloads_inspected": counters["predicates_evaluated"],
            "payloads_copied_and_outputdata_constructed": counters["outputs_constructed"],
            "accepted_results": len(hits), "expected_ids": expected_ids, "ids": got_ids,
            "scores": [float(x.score) for x in hits], "correct": True,
            "latency_ns_instrumented_only": elapsed_ns,
            "tracemalloc_current_bytes_after": current_bytes,
            "tracemalloc_baseline_bytes": trace_baseline_bytes,
            "tracemalloc_peak_bytes_above_start": max(0, peak_bytes - trace_baseline_bytes),
            "rss_before_kib": rss_before, "rss_after_kib": rss_after,
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "note": "tracemalloc and constructor counters are enabled; this latency is not benchmark evidence",
        })
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
