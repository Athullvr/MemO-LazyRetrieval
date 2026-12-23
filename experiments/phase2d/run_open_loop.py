"""Phase 2D open-loop serving, queueing, and saturation benchmark runner.

Generates request arrivals on an independent monotonic schedule (fixed-rate or
seeded Poisson) decoupled from request completion, dispatches into a bounded
FIFO queue served by W explicit worker threads, enforces immediate overload
rejection and per-request deadlines, samples queue depth over time, and performs
bounded draining.

Hot-path timing discipline:
- Five monotonic timestamps per offered request: scheduled_ns, actual_arrival_ns,
  admitted_ns, service_start_ns, completion_ns.
- Generator scheduling delay (actual_arrival - scheduled) is tracked separately
  from server queueing delay (service_start - actual_arrival) to expose any
  coordinated omission or pacer stall.
- Payload equality and object-identity isolation checks run inline only as O(k)
  checks strictly after completion_ns is recorded; full oracle checks (IDs, ties,
  scores, duplicates, filter scope) run strictly POST-DRAIN after steady-state
  CPU/GC measurements stop.
"""

from __future__ import annotations

import argparse
import collections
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
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments/phase2a"))
sys.path.insert(0, str(REPO_ROOT / "experiments/phase2b"))
import run_tail_latency as rtl
import run_boundary as rb

DATA_ROOT = Path("/tmp/memorybench-1cg")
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


class RequestRecord:
    __slots__ = (
        "req_idx",
        "qi",
        "scheduled_ns",
        "actual_arrival_ns",
        "admitted_ns",
        "service_start_ns",
        "completion_ns",
        "deadline_ns",
        "status",
        "qlen_on_arrive",
        "got_ids",
        "got_scores",
        "payload_ok",
        "iso_ok",
        "error",
    )

    def __init__(self, req_idx: int, qi: int, scheduled_ns: int):
        self.req_idx = req_idx
        self.qi = qi
        self.scheduled_ns = scheduled_ns
        self.actual_arrival_ns = 0
        self.admitted_ns = 0
        self.service_start_ns = 0
        self.completion_ns = 0
        self.deadline_ns = 0
        self.status = "unfinished"
        self.qlen_on_arrive = 0
        self.got_ids = None
        self.got_scores = None
        self.payload_ok = None
        self.iso_ok = None
        self.error = None


def build_arrival_schedule(
    rate_rps: float, duration_s: float, pattern: str, seed: int
) -> tuple[list[int], list[int]]:
    """Pre-generate monotonic nanosecond offsets (relative to t0) and query indices."""
    rng = np.random.default_rng(seed)
    horizon_ns = int(duration_s * 1e9)
    offsets: list[int] = []
    if pattern == "fixed":
        interval_ns = 1e9 / rate_rps
        i = 0
        while True:
            t_ns = int(round(i * interval_ns))
            if t_ns >= horizon_ns:
                break
            offsets.append(t_ns)
            i += 1
    elif pattern == "poisson":
        mean_s = 1.0 / rate_rps
        t_s = 0.0
        while True:
            t_s += float(rng.exponential(mean_s))
            t_ns = int(round(t_s * 1e9))
            if t_ns >= horizon_ns:
                break
            offsets.append(t_ns)
    else:
        raise ValueError(f"Unknown arrival pattern: {pattern}")

    qids: list[int] = []
    n_q = len(rtl.QUERY_TEXTS)
    while len(qids) < len(offsets):
        qids.extend(rng.permutation(n_q).tolist())
    return offsets, qids[: len(offsets)]


def pct(arr: np.ndarray, q: float) -> float | None:
    if arr.size == 0:
        return None
    return float(np.percentile(arr, q))


def run_open_loop(args: argparse.Namespace) -> None:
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

    seed = args.seed_base + args.run * 1009 + int(round(args.rate * 10)) + args.workers * 31
    rel_offsets, qids = build_arrival_schedule(args.rate, args.duration_s, args.pattern, seed)
    deadline_ns_budget = int(args.deadline_s * 1e9)
    drain_timeout_ns = int(args.drain_s * 1e9)
    sample_interval_s = args.sample_ms / 1000.0

    telemetry_start = rtl.read_cpu_telemetry()
    start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    with (
        tempfile.TemporaryDirectory(prefix="phase2d-", dir="/tmp") as tmp,
        patch.object(socket.socket, "connect", rtl.deny_network),
        patch.object(socket.socket, "connect_ex", rtl.deny_network),
    ):
        from mem0.vector_stores.faiss import FAISS

        store = FAISS(
            collection_name="phase2d-open-loop",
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
                        "collection_name": "phase2d-open-loop",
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

        def check_payload_iso_inline(raw_res, got_ids: list[str]) -> tuple[bool, bool]:
            if args.mode == "provider":
                p_ok = True
                iso_ok = True
                for item, rid in zip(raw_res, got_ids):
                    if item.payload != payloads[id_to_index[rid]]:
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

        # Sequential warm-up (excluded from steady-state window and queue)
        for qi in range(min(args.warmup_calls, len(rtl.QUERY_TEXTS))):
            res_w = call_once(qi)
            hits_w = res_w if args.mode == "provider" else res_w["results"]
            gids = [str(it.id if args.mode == "provider" else it["id"]) for it in hits_w]
            e_idx, e_sc = expected[qi]
            ok, _ = rb.check_oracle(gids, e_idx, e_sc, ids, id_to_index, vectors, qvectors[qi], effective_target, args.top_k)
            if not ok:
                raise RuntimeError(f"Warmup oracle mismatch q={qi}")

        # Shared bounded FIFO queue & worker coordination
        queue_cap = args.queue_capacity
        q_deque: collections.deque[RequestRecord] = collections.deque()
        cond = threading.Condition()
        in_flight = 0
        stop_accepting = False
        abort_drain = False

        # Queue-depth time series sampled relative to t0
        q_samples_t_ms: list[float] = []
        q_samples_qlen: list[int] = []
        q_samples_inflight: list[int] = []
        sampler_stop = threading.Event()

        # Pre-allocate records list
        reqs: list[RequestRecord] = [None] * len(rel_offsets)  # type: ignore[list-item]
        workers_ready = threading.Barrier(args.workers + 1, timeout=30.0)

        # Clean baseline before steady-state window
        gc.collect()
        gc_before = gc.get_stats()
        cpu_before = time.process_time()
        t0_ref = [0]

        def sampler():
            while not sampler_stop.is_set():
                t0 = t0_ref[0]
                if t0 > 0:
                    now_ns = time.perf_counter_ns()
                    with cond:
                        ql = len(q_deque)
                        inf = in_flight
                    q_samples_t_ms.append(round((now_ns - t0) / 1e6, 2))
                    q_samples_qlen.append(ql)
                    q_samples_inflight.append(inf)
                sampler_stop.wait(sample_interval_s)

        def worker():
            nonlocal in_flight
            workers_ready.wait()
            while True:
                with cond:
                    while not q_deque and not (stop_accepting or abort_drain):
                        cond.wait(timeout=0.05)
                    if abort_drain:
                        return
                    if not q_deque:
                        if stop_accepting:
                            return
                        continue
                    rec = q_deque.popleft()
                    in_flight += 1

                t_start = time.perf_counter_ns()
                rec.service_start_ns = t_start
                if t_start > rec.deadline_ns:
                    rec.status = "timeout_queue"
                    rec.completion_ns = t_start
                    with cond:
                        in_flight -= 1
                    continue

                try:
                    raw_res = call_once(rec.qi)
                    t_end = time.perf_counter_ns()
                    rec.completion_ns = t_end
                    hits = raw_res if args.mode == "provider" else raw_res["results"]
                    gids = [str(it.id if args.mode == "provider" else it["id"]) for it in hits]
                    gscs = [float(it.score if args.mode == "provider" else it["score"]) for it in hits]
                    # For fast provider runs, avoid retaining huge dict graphs; do O(k) inline check
                    # strictly AFTER completion_ns is stamped.
                    if args.mode == "provider":
                        # Sample 100% for correctness unless huge, actually O(10) dict eq is ~3 us
                        p_ok, iso_ok = check_payload_iso_inline(raw_res, gids)
                    else:
                        p_ok, iso_ok = check_payload_iso_inline(raw_res, gids)
                    rec.got_ids = gids
                    rec.got_scores = gscs
                    rec.payload_ok = p_ok
                    rec.iso_ok = iso_ok
                    rec.status = "timeout_exec" if t_end > rec.deadline_ns else "completed_ok"
                except TimeoutError as exc:
                    rec.completion_ns = time.perf_counter_ns()
                    rec.status = "error"
                    rec.error = repr(exc)
                except Exception as exc:
                    rec.completion_ns = time.perf_counter_ns()
                    rec.status = "error"
                    rec.error = repr(exc)
                finally:
                    with cond:
                        in_flight -= 1
                        if stop_accepting and not q_deque and in_flight == 0:
                            cond.notify_all()

        worker_threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
        for t in worker_threads:
            t.start()

        sampler_thread = threading.Thread(target=sampler, daemon=True)
        workers_ready.wait()
        t0 = time.perf_counter_ns()
        t0_ref[0] = t0
        sampler_thread.start()

        # Open-loop arrival pacer (independent of worker completion)
        for idx, (rel_ns, qi) in enumerate(zip(rel_offsets, qids)):
            sched_ns = t0 + rel_ns
            # Sleep until ~0.4ms before deadline, then briefly yield (releases GIL)
            while True:
                rem = sched_ns - time.perf_counter_ns()
                if rem <= 0:
                    break
                if rem > 400_000:
                    time.sleep((rem - 200_000) / 1e9)
                else:
                    time.sleep(0)
            actual_ns = time.perf_counter_ns()
            rec = RequestRecord(idx, qi, sched_ns)
            rec.actual_arrival_ns = actual_ns
            rec.deadline_ns = actual_ns + deadline_ns_budget
            reqs[idx] = rec

            with cond:
                ql = len(q_deque)
                rec.qlen_on_arrive = ql
                if ql >= queue_cap:
                    rec.status = "rejected"
                    rec.admitted_ns = 0
                    rec.completion_ns = actual_ns
                else:
                    rec.admitted_ns = actual_ns
                    rec.status = "queued"
                    q_deque.append(rec)
                    cond.notify()

        gen_end_ns = time.perf_counter_ns()
        # Capture queue depth right at the end of the steady-state arrival window
        with cond:
            end_window_qlen = len(q_deque)
            end_window_inflight = in_flight
            stop_accepting = True
            cond.notify_all()

        # Bounded drain of queued + in-flight requests
        drain_deadline_ns = gen_end_ns + drain_timeout_ns
        while True:
            rem_s = (drain_deadline_ns - time.perf_counter_ns()) / 1e9
            with cond:
                if not q_deque and in_flight == 0:
                    break
                if rem_s <= 0:
                    abort_drain = True
                    while q_deque:
                        leftover = q_deque.popleft()
                        leftover.status = "unfinished"
                    cond.notify_all()
                    break
                cond.wait(timeout=min(0.05, rem_s))

        for t in worker_threads:
            t.join(timeout=1.0)
        drain_end_ns = time.perf_counter_ns()
        sampler_stop.set()
        sampler_thread.join(timeout=1.0)

        cpu_elapsed_s = time.process_time() - cpu_before
        gc_after = gc.get_stats()
        peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # POST-DRAIN correctness verification (outside measured window and GC delta)
    oracle_failures = 0
    payload_failures = 0
    isolation_failures = 0
    score_failures = 0
    exact_order_count = 0
    tie_equivalent_count = 0
    out_of_scope_calls = 0
    duplicate_calls = 0
    error_samples: list[str] = []

    counts = {
        "offered": len(reqs),
        "admitted": 0,
        "rejected": 0,
        "completed_ok": 0,
        "timeout_exec": 0,
        "timeout_queue": 0,
        "error": 0,
        "unfinished": 0,
    }

    gen_delays_ms: list[float] = []
    q_lats_ms: list[float] = []
    svc_lats_ms: list[float] = []
    resp_lats_ms: list[float] = []
    sched_to_resp_ms: list[float] = []
    all_completed_resp_ms: list[float] = []
    all_completed_svc_ms: list[float] = []
    all_completed_q_ms: list[float] = []

    # Separate in-window completions vs drain completions for steady-state accounting
    in_window_completed_ok = 0
    in_window_completed_all = 0

    for rec in reqs:
        st = rec.status
        if st == "queued":
            st = "unfinished"
        counts[st] += 1
        if rec.admitted_ns > 0:
            counts["admitted"] += 1

        gd = (rec.actual_arrival_ns - rec.scheduled_ns) / 1e6
        gen_delays_ms.append(gd)

        if st in ("completed_ok", "timeout_exec"):
            qm = (rec.service_start_ns - rec.actual_arrival_ns) / 1e6
            sm = (rec.completion_ns - rec.service_start_ns) / 1e6
            rm = (rec.completion_ns - rec.actual_arrival_ns) / 1e6
            srm = (rec.completion_ns - rec.scheduled_ns) / 1e6
            all_completed_q_ms.append(qm)
            all_completed_svc_ms.append(sm)
            all_completed_resp_ms.append(rm)
            sched_to_resp_ms.append(srm)
            if st == "completed_ok":
                q_lats_ms.append(qm)
                svc_lats_ms.append(sm)
                resp_lats_ms.append(rm)
            if rec.completion_ns <= gen_end_ns:
                in_window_completed_all += 1
                if st == "completed_ok":
                    in_window_completed_ok += 1

            # Oracle verification
            gids = rec.got_ids or []
            gscs = rec.got_scores or []
            e_idx, e_sc = expected[rec.qi]
            wanted = [ids[i] for i in e_idx]
            ok, tie_eq = rb.check_oracle(gids, e_idx, e_sc, ids, id_to_index, vectors, qvectors[rec.qi], effective_target, args.top_k)
            s_delta = max((abs(a - b) for a, b in zip(gscs, e_sc)), default=0.0) if args.mode == "provider" else None
            s_ok = s_delta is None or s_delta <= 2e-5
            oos = any(not effective_target[id_to_index[i]] for i in gids)
            dups = len(gids) - len(set(gids))
            if not ok:
                oracle_failures += 1
            if not rec.payload_ok:
                payload_failures += 1
            if not rec.iso_ok:
                isolation_failures += 1
            if not s_ok:
                score_failures += 1
            if gids == wanted:
                exact_order_count += 1
            elif tie_eq:
                tie_equivalent_count += 1
            if oos:
                out_of_scope_calls += 1
            if dups:
                duplicate_calls += 1
        elif st == "timeout_queue":
            qm = (rec.service_start_ns - rec.actual_arrival_ns) / 1e6
            all_completed_q_ms.append(qm)
        elif st == "error" and rec.error and len(error_samples) < 5:
            error_samples.append(rec.error)

    end_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    telemetry_end = rtl.read_cpu_telemetry()
    actual_gen_wall_s = (gen_end_ns - t0) / 1e9
    total_wall_s = (drain_end_ns - t0) / 1e9
    gc_delta = [
        {
            "gen": i,
            "collections": gc_after[i]["collections"] - gc_before[i]["collections"],
            "collected": gc_after[i]["collected"] - gc_before[i]["collected"],
            "uncollectable": gc_after[i]["uncollectable"] - gc_before[i]["uncollectable"],
        }
        for i in range(len(gc_before))
    ]

    # Queue growth slope during steady-state window (req/s)
    if len(q_samples_t_ms) >= 4:
        tx = np.asarray(q_samples_t_ms, dtype=np.float64) / 1000.0
        qy = np.asarray(q_samples_qlen, dtype=np.float64)
        mask = tx <= args.duration_s
        if mask.sum() >= 3:
            slope = float(np.polyfit(tx[mask], qy[mask], 1)[0])
        else:
            slope = 0.0
        max_qlen = int(qy[mask].max()) if mask.any() else int(qy.max())
        mean_qlen = float(qy[mask].mean()) if mask.any() else float(qy.mean())
    else:
        slope = 0.0
        max_qlen = max((r.qlen_on_arrive for r in reqs), default=0)
        mean_qlen = float(np.mean([r.qlen_on_arrive for r in reqs])) if reqs else 0.0

    # Accounting invariant
    accounted = (
        counts["completed_ok"]
        + counts["timeout_exec"]
        + counts["timeout_queue"]
        + counts["rejected"]
        + counts["error"]
        + counts["unfinished"]
    )
    assert accounted == counts["offered"], f"Accounting mismatch: {accounted} != {counts['offered']}"

    gd_arr = np.asarray(gen_delays_ms, dtype=np.float64)
    q_arr = np.asarray(all_completed_q_ms, dtype=np.float64)
    svc_arr = np.asarray(all_completed_svc_ms, dtype=np.float64)
    resp_arr = np.asarray(all_completed_resp_ms, dtype=np.float64)
    sresp_arr = np.asarray(sched_to_resp_ms, dtype=np.float64)
    ok_resp_arr = np.asarray(resp_lats_ms, dtype=np.float64)

    actual_gen_rps = counts["offered"] / actual_gen_wall_s if actual_gen_wall_s > 0 else 0.0
    admitted_rps = counts["admitted"] / actual_gen_wall_s if actual_gen_wall_s > 0 else 0.0
    completed_ok_window_rps = in_window_completed_ok / actual_gen_wall_s if actual_gen_wall_s > 0 else 0.0
    completed_all_window_rps = in_window_completed_all / actual_gen_wall_s if actual_gen_wall_s > 0 else 0.0
    completed_total_rps = (counts["completed_ok"] + counts["timeout_exec"]) / total_wall_s if total_wall_s > 0 else 0.0
    cpu_cores_used = cpu_elapsed_s / total_wall_s if total_wall_s > 0 else 0.0

    # Compact per-request columnar archive (rounded to integer ns offsets for lossless compact JSON)
    req_table = {
        "status": [r.status for r in reqs],
        "qi": [r.qi for r in reqs],
        "sched_ns": [r.scheduled_ns - t0 for r in reqs],
        "arr_ns": [r.actual_arrival_ns - t0 for r in reqs],
        "qlen_arrive": [r.qlen_on_arrive for r in reqs],
        "q_ns": [(r.service_start_ns - r.actual_arrival_ns) if r.service_start_ns > 0 else None for r in reqs],
        "svc_ns": [(r.completion_ns - r.service_start_ns) if (r.service_start_ns > 0 and r.completion_ns > 0 and r.status in ("completed_ok", "timeout_exec", "error")) else None for r in reqs],
    }

    output = {
        "phase": "phase2d-open-loop-queueing",
        "config_id": f"{args.mode}-{args.workload}-{args.pattern}-w{args.workers}-r{int(round(args.rate))}",
        "mode": args.mode,
        "workload": args.workload,
        "pattern": args.pattern,
        "size": args.size,
        "eligibility_pct": elig_pct,
        "layout": layout,
        "filter_mode": filter_mode,
        "top_k": args.top_k,
        "workers": args.workers,
        "queue_capacity": queue_cap,
        "deadline_s": args.deadline_s,
        "duration_s": args.duration_s,
        "drain_s": args.drain_s,
        "offered_rate_rps": args.rate,
        "actual_generated_rps": actual_gen_rps,
        "admitted_rps": admitted_rps,
        "completed_ok_window_rps": completed_ok_window_rps,
        "completed_all_window_rps": completed_all_window_rps,
        "completed_total_rps": completed_total_rps,
        "variant": variant,
        "run": args.run,
        "order_slot": args.order_slot,
        "seed": seed,
        "actual_gen_wall_s": actual_gen_wall_s,
        "total_wall_s": total_wall_s,
        "cpu_elapsed_s": cpu_elapsed_s,
        "cpu_cores_utilized": cpu_cores_used,
        "peak_process_rss_kib": peak_rss_kib,
        "gc_delta": gc_delta,
        "counts": counts,
        "in_window_completed_ok": in_window_completed_ok,
        "in_window_completed_all": in_window_completed_all,
        "queue_stats": {
            "max_qlen": max_qlen,
            "mean_qlen": mean_qlen,
            "end_window_qlen": end_window_qlen,
            "end_window_inflight": end_window_inflight,
            "growth_slope_rps": slope,
        },
        "latency_ms": {
            "gen_delay": {"p50": pct(gd_arr, 50), "p95": pct(gd_arr, 95), "p99": pct(gd_arr, 99), "max": float(gd_arr.max()) if gd_arr.size else None},
            "queue_all": {"p50": pct(q_arr, 50), "p95": pct(q_arr, 95), "p99": pct(q_arr, 99), "max": float(q_arr.max()) if q_arr.size else None},
            "service_all": {"p50": pct(svc_arr, 50), "p95": pct(svc_arr, 95), "p99": pct(svc_arr, 99), "max": float(svc_arr.max()) if svc_arr.size else None},
            "response_all": {"p50": pct(resp_arr, 50), "p95": pct(resp_arr, 95), "p99": pct(resp_arr, 99), "max": float(resp_arr.max()) if resp_arr.size else None},
            "sched_to_response_all": {"p50": pct(sresp_arr, 50), "p95": pct(sresp_arr, 95), "p99": pct(sresp_arr, 99), "max": float(sresp_arr.max()) if sresp_arr.size else None},
            "response_ok_only": {"p50": pct(ok_resp_arr, 50), "p95": pct(ok_resp_arr, 95), "p99": pct(ok_resp_arr, 99), "max": float(ok_resp_arr.max()) if ok_resp_arr.size else None},
        },
        "correctness_summary": {
            "oracle_failures": oracle_failures,
            "payload_failures": payload_failures,
            "isolation_failures": isolation_failures,
            "score_failures": score_failures,
            "exact_order_count": exact_order_count,
            "tie_equivalent_count": tie_equivalent_count,
            "out_of_scope_calls": out_of_scope_calls,
            "duplicate_calls": duplicate_calls,
        },
        "error_samples": error_samples,
        "queue_timeseries": {
            "t_ms": q_samples_t_ms,
            "qlen": q_samples_qlen,
            "inflight": q_samples_inflight,
        },
        "source_sha256": source_sha256,
        "model_load_ns_excluded": model_load_ns,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "platform": platform.platform(),
        "telemetry_start": telemetry_start,
        "telemetry_end": telemetry_end,
        "requests": req_table,
    }
    out_path.write_text(json.dumps(output) + "\n")

    print(
        json.dumps(
            {
                "config_id": output["config_id"],
                "variant": variant,
                "run": args.run,
                "off": counts["offered"],
                "ok": counts["completed_ok"],
                "rej": counts["rejected"],
                "to_q": counts["timeout_queue"],
                "to_e": counts["timeout_exec"],
                "unf": counts["unfinished"],
                "ok_rps": round(completed_ok_window_rps, 1),
                "gd_p99": round(output["latency_ms"]["gen_delay"]["p99"] or 0.0, 2),
                "q_p95": round(output["latency_ms"]["queue_all"]["p95"] or 0.0, 1),
                "svc_p95": round(output["latency_ms"]["service_all"]["p95"] or 0.0, 1),
                "resp_p95": round(output["latency_ms"]["response_all"]["p95"] or 0.0, 1),
                "resp_p99": round(output["latency_ms"]["response_all"]["p99"] or 0.0, 1),
                "qmax": max_qlen,
                "qend": end_window_qlen,
                "core": round(cpu_cores_used, 2),
                "gc2": gc_delta[2]["collections"],
                "rss_mb": round(peak_rss_kib / 1024.0, 0),
                "of": oracle_failures,
                "pf": payload_failures,
                "iso": isolation_failures,
                "err": counts["error"],
            }
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("provider", "mem0-real"))
    p.add_argument("--workload", choices=("nat10", "adv10", "sparse0p1", "unfiltered"), required=True)
    p.add_argument("--pattern", choices=("fixed", "poisson"), default="fixed")
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--rate", type=float, required=True)
    p.add_argument("--duration-s", type=float, default=3.0)
    p.add_argument("--drain-s", type=float, default=4.0)
    p.add_argument("--deadline-s", type=float, default=1.0)
    p.add_argument("--queue-capacity", type=int, default=64)
    p.add_argument("--sample-ms", type=float, default=20.0)
    p.add_argument("--size", type=int, default=10000)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--warmup-calls", type=int, default=20)
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--order-slot", type=int, default=0)
    p.add_argument("--seed-base", type=int, default=20260501)
    p.add_argument("--expected-variant", choices=("pr7103", "lazy"))
    p.add_argument("--output", required=True)
    run_open_loop(p.parse_args())


if __name__ == "__main__":
    main()
