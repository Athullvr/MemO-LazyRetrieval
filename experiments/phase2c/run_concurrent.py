"""Phase 2C closed-loop concurrent read-only retrieval benchmark & correctness validator.

Evaluates simultaneous read-only requests against a single shared immutable FAISS
index (provider mode) or Memory + shared SentenceTransformer model (mem0-real mode)
using ThreadPoolExecutor with a Barrier start. All correctness checks (oracle, ties,
scores, payload equality, object-identity isolation, duplicates, filter compliance)
run strictly OUTSIDE each request's perf_counter_ns() timer.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import resource
import socket
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments/phase2a"))
sys.path.insert(0, str(REPO_ROOT / "experiments/phase2b"))
import run_tail_latency as rtl
import run_boundary as rb

DATA_ROOT = Path("/tmp/memorybench-1cg")
PROVENANCE_PATH = REPO_ROOT / "results/phase1c/1cg-provenance.json"
EXPECTED_SOURCE_SHA256 = rtl.EXPECTED_SOURCE_SHA256


def workload_spec(workload: str) -> tuple[float, str, str]:
    if workload == "nat10":
        return 10.0, "natural", "scope"
    if workload == "adv10":
        return 10.0, "adversarial", "scope"
    if workload == "sparse0p1":
        return 0.1, "adversarial", "scope"
    if workload == "unfiltered":
        return 100.0, "natural", "none"
    raise ValueError(f"Unknown workload: {workload}")


def run_concurrent(args: argparse.Namespace) -> None:
    out_path = Path(args.output)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    elig_pct, layout, filter_mode = workload_spec(args.workload)
    _, records, vectors, qvectors, existing_masks = rtl.load_artifacts(DATA_ROOT, args.size)
    scope_target = rb.build_target_mask(vectors, qvectors, existing_masks, elig_pct, layout, args.size)
    effective_target = scope_target if filter_mode == "scope" else np.ones(args.size, dtype=bool)
    filter_config = {"user_id": "target"} if filter_mode == "scope" else None
    payloads = rb.build_payloads(records, scope_target, "default", 0, 8, 0)
    ids = [r["id"] for r in records]
    id_to_index = {v: i for i, v in enumerate(ids)}
    qvector_lists = [v.tolist() for v in qvectors]
    min_score = 0.0 if args.mode == "mem0-real" else None
    expected = rb.exact_expected_general(vectors, qvectors, effective_target, args.top_k, min_score=min_score)

    import mem0.vector_stores.faiss as faiss_mod

    source_file = Path(faiss_mod.__file__).resolve()
    source_bytes = source_file.read_bytes()
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    variant = (
        "lazy"
        if b"# Preserve PR #7103's full-index candidate ranking" in source_bytes
        else "pr7103"
    )
    if args.expected_variant and args.expected_variant != variant:
        raise RuntimeError(f"Expected variant {args.expected_variant}, got {variant}")
    if source_sha256 != EXPECTED_SOURCE_SHA256[variant]:
        raise RuntimeError(f"Unexpected source SHA-256 for {variant}: {source_sha256}")

    assert args.total_requests % args.concurrency == 0, "total_requests must be divisible by concurrency"
    reqs_per_worker = args.total_requests // args.concurrency
    base_seed = args.seed_base + args.run * 1000 + args.concurrency * 13

    telemetry_start = rtl.read_cpu_telemetry()
    start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    with (
        tempfile.TemporaryDirectory(prefix="phase2c-", dir="/tmp") as tmp,
        patch.object(socket.socket, "connect", rtl.deny_network),
        patch.object(socket.socket, "connect_ex", rtl.deny_network),
    ):
        from mem0.vector_stores.faiss import FAISS

        store = FAISS(
            collection_name="phase2c-concurrent",
            path=str(Path(tmp) / "index"),
            distance_strategy="cosine",
            embedding_model_dims=384,
        )
        store.insert(vectors.tolist(), payloads, ids)

        real_mem = None
        model_load_ns = None
        if args.mode == "mem0-real":
            import torch

            torch.set_num_threads(1)
            t_m0 = time.perf_counter_ns()
            local_model = rtl.model_instance()
            model_load_ns = time.perf_counter_ns() - t_m0

            class SharedLocalMiniLM:
                def embed(self, text, memory_action=None):
                    val = local_model.encode(
                        [text], normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
                    )[0]
                    return np.asarray(val, dtype=np.float32).tolist()

                def embed_batch(self, texts, memory_action="search"):
                    vals = local_model.encode(
                        texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
                    )
                    return np.asarray(vals, dtype=np.float32).tolist()

            from mem0 import Memory

            config = {
                "vector_store": {
                    "provider": "faiss",
                    "config": {
                        "collection_name": "phase2c-concurrent",
                        "path": str(Path(tmp) / "index"),
                        "distance_strategy": "cosine",
                        "embedding_model_dims": 384,
                    },
                },
                "history_db_path": str(Path(tmp) / "history.db"),
            }
            with (
                patch("mem0.memory.main.EmbedderFactory.create", return_value=SharedLocalMiniLM()),
                patch("mem0.memory.main.LlmFactory.create", return_value=object()),
                patch("mem0.memory.main.VectorStoreFactory.create", return_value=store),
            ):
                real_mem = Memory.from_config(config)

        def call_once(qi: int):
            if args.mode == "provider":
                return store.search(rtl.QUERY_TEXTS[qi], qvector_lists[qi], top_k=args.top_k, filters=filter_config)
            return real_mem.search(rtl.QUERY_TEXTS[qi], filters=filter_config, top_k=args.top_k, threshold=0.0)

        def check_payload_and_isolation(raw_res, got_ids: list[str]) -> tuple[bool, bool]:
            if args.mode == "provider":
                p_ok = True
                iso_ok = True
                for item, rid in zip(raw_res, got_ids):
                    idx = id_to_index[rid]
                    if item.payload != payloads[idx]:
                        p_ok = False
                    if item.payload is store.docstore[rid]:
                        iso_ok = False
                return p_ok, iso_ok
            p_ok = True
            for item, rid in zip(raw_res["results"], got_ids):
                ep = payloads[id_to_index[rid]]
                if item.get("memory") != ep["data"] or item.get("user_id") != ep["user_id"]:
                    p_ok = False
                if item.get("agent_id") != ep["agent_id"] or item.get("run_id") != ep["run_id"]:
                    p_ok = False
                meta = item.get("metadata") or {}
                for mk in ("project", "category", "history", "payload_blob"):
                    if meta.get(mk) != ep[mk]:
                        p_ok = False
            return p_ok, True

        # Sequential warm-up (excluded from measured window)
        for qi in range(min(args.warmup_calls, len(rtl.QUERY_TEXTS))):
            res_w = call_once(qi)
            hits_w = res_w if args.mode == "provider" else res_w["results"]
            gids = [str(it.id if args.mode == "provider" else it["id"]) for it in hits_w]
            e_idx, e_sc = expected[qi]
            ok, _ = rb.check_oracle(gids, e_idx, e_sc, ids, id_to_index, vectors, qvectors[qi], effective_target, args.top_k)
            if not ok:
                raise RuntimeError(f"Warmup oracle mismatch q={qi}")

        # Pre-generate deterministic query schedules per worker (before barrier)
        worker_schedules = []
        for wid in range(args.concurrency):
            rng = np.random.default_rng(base_seed + wid * 97)
            seq = []
            while len(seq) < reqs_per_worker:
                seq.extend(rng.permutation(len(rtl.QUERY_TEXTS)).tolist())
            worker_schedules.append(seq[:reqs_per_worker])

        barrier = threading.Barrier(args.concurrency, timeout=30.0)
        gc.collect()
        gc_before = gc.get_stats()
        cpu_before = time.process_time()
        wall_t0_ref = [0]
        wall_t1_ref = [0]
        start_lock = threading.Lock()
        end_lock = threading.Lock()

        def worker(wid: int) -> dict:
            q_seq = worker_schedules[wid]
            lats: list[int] = []
            qids: list[int] = []
            err_cnt = to_cnt = ofail = pfail = sfail = iso_fail = exact_cnt = tie_cnt = oos_cnt = dup_cnt = 0
            err_samples: list[str] = []

            barrier.wait()
            with start_lock:
                if wall_t0_ref[0] == 0:
                    wall_t0_ref[0] = time.perf_counter_ns()

            for qi in q_seq:
                qids.append(qi)
                t0 = time.perf_counter_ns()
                try:
                    raw_res = call_once(qi)
                    el = time.perf_counter_ns() - t0
                except TimeoutError as exc:
                    el = time.perf_counter_ns() - t0
                    lats.append(el)
                    to_cnt += 1
                    err_cnt += 1
                    if len(err_samples) < 3:
                        err_samples.append(repr(exc))
                    continue
                except Exception as exc:
                    el = time.perf_counter_ns() - t0
                    lats.append(el)
                    err_cnt += 1
                    if len(err_samples) < 3:
                        err_samples.append(repr(exc))
                    continue

                lats.append(el)
                hits = raw_res if args.mode == "provider" else raw_res["results"]
                gids = [str(it.id if args.mode == "provider" else it["id"]) for it in hits]
                gscs = [float(it.score if args.mode == "provider" else it["score"]) for it in hits]
                e_idx, e_sc = expected[qi]
                wanted = [ids[i] for i in e_idx]
                ok, tie_eq = rb.check_oracle(gids, e_idx, e_sc, ids, id_to_index, vectors, qvectors[qi], effective_target, args.top_k)
                p_ok, iso_ok = check_payload_and_isolation(raw_res, gids)
                s_delta = max((abs(a - b) for a, b in zip(gscs, e_sc)), default=0.0) if args.mode == "provider" else None
                s_ok = s_delta is None or s_delta <= 2e-5
                oos = any(not effective_target[id_to_index[i]] for i in gids)
                dups = len(gids) - len(set(gids))

                if not ok:
                    ofail += 1
                if not p_ok:
                    pfail += 1
                if not iso_ok:
                    iso_fail += 1
                if not s_ok:
                    sfail += 1
                if gids == wanted:
                    exact_cnt += 1
                elif tie_eq:
                    tie_cnt += 1
                if oos:
                    oos_cnt += 1
                if dups:
                    dup_cnt += 1

            with end_lock:
                wall_t1_ref[0] = max(wall_t1_ref[0], time.perf_counter_ns())

            return {
                "wid": wid,
                "latency_ns": lats,
                "query_ids": qids,
                "error_count": err_cnt,
                "timeout_count": to_cnt,
                "oracle_failures": ofail,
                "payload_failures": pfail,
                "isolation_failures": iso_fail,
                "score_failures": sfail,
                "exact_order_count": exact_cnt,
                "tie_equivalent_count": tie_cnt,
                "out_of_scope_calls": oos_cnt,
                "duplicate_calls": dup_cnt,
                "error_samples": err_samples,
            }

        all_lats: list[int] = []
        worker_errors = []
        totals = {
            "error_count": 0, "timeout_count": 0, "oracle_failures": 0,
            "payload_failures": 0, "isolation_failures": 0, "score_failures": 0,
            "exact_order_count": 0, "tie_equivalent_count": 0,
            "out_of_scope_calls": 0, "duplicate_calls": 0,
        }
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(worker, w) for w in range(args.concurrency)]
            for fut in as_completed(futs, timeout=180.0):
                wres = fut.result()
                all_lats.extend(wres["latency_ns"])
                for k in totals:
                    totals[k] += wres[k]
                if wres["error_samples"]:
                    worker_errors.extend(wres["error_samples"])

        cpu_elapsed_s = time.process_time() - cpu_before
        wall_elapsed_s = (wall_t1_ref[0] - wall_t0_ref[0]) / 1e9
        gc_after = gc.get_stats()
        peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    end_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    telemetry_end = rtl.read_cpu_telemetry()
    gc_delta = [
        {
            "gen": i,
            "collections": gc_after[i]["collections"] - gc_before[i]["collections"],
            "collected": gc_after[i]["collected"] - gc_before[i]["collected"],
            "uncollectable": gc_after[i]["uncollectable"] - gc_before[i]["uncollectable"],
        }
        for i in range(len(gc_before))
    ]
    completed_ok = len(all_lats) - totals["error_count"]
    throughput_rps = completed_ok / wall_elapsed_s if wall_elapsed_s > 0 else 0.0
    cpu_cores_used = cpu_elapsed_s / wall_elapsed_s if wall_elapsed_s > 0 else 0.0

    output = {
        "phase": "phase2c-concurrent-retrieval",
        "config_id": f"{args.mode}-{args.workload}-c{args.concurrency}",
        "mode": args.mode,
        "workload": args.workload,
        "size": args.size,
        "eligibility_pct": elig_pct,
        "layout": layout,
        "filter_mode": filter_mode,
        "top_k": args.top_k,
        "concurrency": args.concurrency,
        "total_requests": len(all_lats),
        "completed_ok": completed_ok,
        "variant": variant,
        "run": args.run,
        "order_slot": args.order_slot,
        "wall_elapsed_s": wall_elapsed_s,
        "cpu_elapsed_s": cpu_elapsed_s,
        "cpu_cores_utilized": cpu_cores_used,
        "throughput_rps": throughput_rps,
        "peak_process_rss_kib": peak_rss_kib,
        "gc_delta": gc_delta,
        "source_sha256": source_sha256,
        "model_load_ns_excluded": model_load_ns,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "platform": platform.platform(),
        "telemetry_start": telemetry_start,
        "telemetry_end": telemetry_end,
        "correctness_summary": totals,
        "error_samples": worker_errors[:10],
        "latency_ns": all_lats,
    }
    out_path.write_text(json.dumps(output) + "\n")
    arr = np.asarray(all_lats, dtype=np.float64) / 1e6
    print(
        json.dumps(
            {
                "config_id": output["config_id"],
                "variant": variant,
                "run": args.run,
                "n": len(arr),
                "rps": round(throughput_rps, 2),
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "p99_ms": round(float(np.percentile(arr, 99)), 3),
                "cpu_cores": round(cpu_cores_used, 2),
                "rss_mb": round(peak_rss_kib / 1024.0, 1),
                "gc2": gc_delta[2]["collections"],
                "err": totals["error_count"],
                "of": totals["oracle_failures"],
                "pf": totals["payload_failures"],
                "iso": totals["isolation_failures"],
            }
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("provider", "mem0-real"))
    p.add_argument("--workload", choices=("nat10", "adv10", "sparse0p1", "unfiltered"), required=True)
    p.add_argument("--concurrency", type=int, choices=(1, 2, 4, 8, 16), required=True)
    p.add_argument("--size", type=int, default=10000)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--total-requests", type=int, default=320)
    p.add_argument("--warmup-calls", type=int, default=20)
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--order-slot", type=int, default=0)
    p.add_argument("--seed-base", type=int, default=20260401)
    p.add_argument("--expected-variant", choices=("pr7103", "lazy"))
    p.add_argument("--output", required=True)
    run_concurrent(p.parse_args())


if __name__ == "__main__":
    main()
