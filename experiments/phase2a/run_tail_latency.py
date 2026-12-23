"""Phase 2A controlled tail-latency benchmark runner for MemO-LazyRetrieval.

Reuses the verified Phase 1C-G synthetic corpus, embeddings, Mem0 pinned commit
variants B (reconstructed PR #7103 full-index correction) and C (lazy result
materialization), and independent filtered NumPy oracle.

All oracle checks (IDs, ordering/ties, scores, metadata payloads, counts, and
filter compliance) execute strictly OUTSIDE the per-request perf_counter_ns()
timer so verification overhead never contaminates measured latency.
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
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"
    / MODEL_REVISION
)
DEFAULT_DATA_ROOT = Path("/tmp/memorybench-1cg")
REPO_ROOT = Path(__file__).resolve().parents[2]
PROVENANCE_PATH = REPO_ROOT / "results/phase1c/1cg-provenance.json"

QUERY_TEXTS = [
    "Which database was chosen for the project's financial ledger and why?",
    "What authentication flow protects the public API?",
    "Which deployment platform runs the background event processor?",
    "What timeout was changed after the gateway retry incident?",
    "Which test framework and fixture style does the team prefer?",
    "What is the developer's preference for pull request size and review notes?",
    "Which API response format is used for validation errors?",
    "What queue handles asynchronous image processing?",
    "Which schema field stores the customer organization identifier?",
    "What was the previous storage choice before the migration?",
    "Which service uses Redis for short-lived session state?",
    "What version of the runtime is pinned in the deployment container?",
    "How does the service verify signed webhook requests?",
    "What change fixed the daylight-saving timestamp bug?",
    "Which monitoring signal exposed the slow database query?",
    "What naming convention is preferred for database migrations?",
    "Which framework is used for the internal administration endpoint?",
    "What is the documented rollback procedure for the release?",
    "Which dependency was removed after the compatibility issue?",
    "How are personal preferences separated from project decisions?",
]

EXPECTED_SOURCE_SHA256 = {
    "pr7103": "5fd5b5190c8f94b2403d8841b58ed97b3893d8ba6754ccd14f28855a7efab7d5",
    "lazy": "fad20340301a1c3c55e9919ae6a6afe2ddacb94180650ab2bc85aef19350007e",
}


def deny_network(*_args, **_kwargs):
    raise RuntimeError("network disabled in Phase 2A local benchmark")


def rss_kib() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def read_cpu_telemetry() -> dict:
    """Read accessible Linux CPU frequency, temperature, and load telemetry."""
    info: dict = {"loadavg": list(os.getloadavg())}
    mhz = []
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("cpu MHz"):
                mhz.append(float(line.split(":", 1)[1].strip()))
        if mhz:
            info["cpu_mhz_min"] = min(mhz)
            info["cpu_mhz_max"] = max(mhz)
            info["cpu_mhz_mean"] = round(sum(mhz) / len(mhz), 2)
    except OSError:
        pass

    temps_c = {}
    thermal_root = Path("/sys/class/thermal")
    if thermal_root.is_dir():
        for zone in sorted(thermal_root.glob("thermal_zone*")):
            try:
                t_type = (zone / "type").read_text().strip()
                t_raw = int((zone / "temp").read_text().strip())
                temps_c[f"{zone.name}:{t_type}"] = round(t_raw / 1000.0, 1)
            except (OSError, ValueError):
                continue
    if temps_c:
        info["thermal_c"] = temps_c
    return info


def load_artifacts(data_root: Path, size: int):
    manifest = json.loads(PROVENANCE_PATH.read_text())
    data_path = data_root / "memory-records.jsonl"
    vectors_path = data_root / "embeddings-10000.npz"
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != manifest["record_jsonl_sha256"]:
        raise ValueError("record artifact SHA-256 mismatch vs 1cg-provenance.json")
    if hashlib.sha256(vectors_path.read_bytes()).hexdigest() != manifest["embedding_npz_sha256"]:
        raise ValueError("embedding artifact SHA-256 mismatch vs 1cg-provenance.json")
    records = [json.loads(line) for line in data_path.read_text().splitlines()[:size]]
    with np.load(vectors_path) as pack:
        vectors = pack["vectors"][:size].copy()
        qvectors = pack["query_vectors"].copy()
        masks = {
            layout: pack[f"{size}_{layout}_target"].copy()
            for layout in ("natural", "adversarial")
        }
    return manifest, records, vectors, qvectors, masks


def make_payloads(records: list[dict], target_mask: np.ndarray) -> list[dict]:
    payloads = []
    for row, target in zip(records, target_mask):
        payloads.append(
            {
                "user_id": "target" if target else f"user-{int(row['id'][-1], 16) % 9}",
                "agent_id": row["agent_id"],
                "run_id": row["run_id"],
                "project": row["project"],
                "category": row["category"],
                "data": row["text"],
                "history": {
                    "record_kind": row["category"],
                    "source": "synthetic",
                    "flags": ["stable-id", "local"],
                },
                "payload_blob": row["payload_blob"],
            }
        )
    return payloads


def exact_expected(vectors: np.ndarray, query_vectors: np.ndarray, target_mask: np.ndarray, k: int = 10):
    result = []
    eligible = np.flatnonzero(target_mask)
    for q in query_vectors:
        sims = vectors @ q
        order = eligible[np.argsort(-sims[eligible], kind="stable")[:k]]
        result.append((order.tolist(), sims[order].astype(float).tolist()))
    return result


def matches_exact_with_boundary_ties(
    got_ids: list[str],
    expected_indices: list[int],
    expected_scores: list[float],
    ids: list[str],
    id_to_index: dict[str, int],
    vectors: np.ndarray,
    query_vector: np.ndarray,
    target_mask: np.ndarray,
    k: int = 10,
) -> tuple[bool, bool]:
    """Returns (oracle_correct, tie_equivalent)."""
    wanted = [ids[i] for i in expected_indices]
    if got_ids == wanted:
        return True, False
    expected_count = min(k, int(target_mask.sum()))
    if len(got_ids) != expected_count or len(set(got_ids)) != len(got_ids):
        return False, False
    try:
        got_indices = [id_to_index[value] for value in got_ids]
    except KeyError:
        return False, False
    if not all(target_mask[i] for i in got_indices):
        return False, False
    expected_set = set(expected_indices)
    got_set = set(got_indices)
    if got_set == expected_set:
        actual = vectors[got_indices] @ query_vector
        ok = all(abs(float(a) - float(b)) <= 1e-7 for a, b in zip(actual, expected_scores))
        return ok, ok
    if not expected_indices:
        return False, False
    boundary = float(expected_scores[-1])
    sims = vectors @ query_vector
    tie_set = set(np.flatnonzero(np.abs(sims - boundary) <= 1e-7).tolist())
    tie_set &= set(np.flatnonzero(target_mask).tolist())
    ok = (
        got_set - expected_set <= tie_set
        and expected_set - got_set <= tie_set
        and len(got_set) == len(expected_set)
    )
    return ok, ok


def model_instance():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(str(MODEL_SNAPSHOT), device="cpu", local_files_only=True)


def run_benchmark(args: argparse.Namespace) -> None:
    out_path = Path(args.output)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest, records, vectors, qvectors, masks = load_artifacts(Path(args.data_root), args.size)
    scope_target = masks[args.layout]
    target = scope_target if args.filter_mode == "scope" else np.ones(args.size, dtype=bool)
    filter_config = {"user_id": "target"} if args.filter_mode == "scope" else None
    payloads = make_payloads(records, scope_target)
    ids = [r["id"] for r in records]
    id_to_index = {value: i for i, value in enumerate(ids)}
    qvector_lists = [v.tolist() for v in qvectors]
    expected = exact_expected(vectors, qvectors, target, k=args.top_k)

    # Pre-check Mem0 FAISS variant and source SHA-256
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
        raise RuntimeError(
            f"Unexpected source SHA-256 for {variant}: {source_sha256} != {EXPECTED_SOURCE_SHA256[variant]}"
        )

    thread_conf = {
        k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    gc_thresholds_initial = list(gc.get_threshold())
    gc_enabled_initial = gc.isenabled()

    schedule_seed = args.seed_base + args.run * 1000 + args.size + (0 if args.layout == "natural" else 1)
    schedule_rng = np.random.default_rng(schedule_seed)
    schedule = [schedule_rng.permutation(len(QUERY_TEXTS)).tolist() for _ in range(args.rounds)]
    timed_order = [qi for group in schedule for qi in group]
    warm_order = list(range(len(QUERY_TEXTS)))[: args.warmup_calls]
    if args.warmup_calls > len(QUERY_TEXTS):
        warm_order = [i % len(QUERY_TEXTS) for i in range(args.warmup_calls)]

    telemetry_start = read_cpu_telemetry()
    start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # Optional GC callback instrumentation (diagnostic mode ONLY; never in primary runs)
    gc_events: list[dict] = []
    current_call_ref = [-1]
    gc_cb = None
    if args.track_gc:
        def _gc_callback(phase, info):
            gc_events.append(
                {
                    "call": current_call_ref[0],
                    "phase": phase,
                    "gen": info.get("generation"),
                    "collected": info.get("collected"),
                    "uncollectable": info.get("uncollectable"),
                    "t_ns": time.perf_counter_ns(),
                }
            )
        gc_cb = _gc_callback

    with (
        tempfile.TemporaryDirectory(prefix="phase2a-", dir="/tmp") as tmp,
        patch.object(socket.socket, "connect", deny_network),
        patch.object(socket.socket, "connect_ex", deny_network),
    ):
        from mem0.vector_stores.faiss import FAISS

        rss_before_init = rss_kib()
        t_init0 = time.perf_counter_ns()
        store = FAISS(
            collection_name="phase2a-tail",
            path=str(Path(tmp) / "index"),
            distance_strategy="cosine",
            embedding_model_dims=384,
        )
        backend_init_ns = time.perf_counter_ns() - t_init0
        rss_after_init = rss_kib()

        t_ins0 = time.perf_counter_ns()
        store.insert(vectors.tolist(), payloads, ids)
        index_insert_ns = time.perf_counter_ns() - t_ins0
        rss_after_insert = rss_kib()

        real_mem = None
        embedder = None
        model_load_ns = None
        memory_init_ns = None
        if args.mode in ("mem0-real", "mem0-cached"):
            local_model = None
            if args.mode == "mem0-real":
                import torch

                torch.set_num_threads(1)
                t_m0 = time.perf_counter_ns()
                local_model = model_instance()
                model_load_ns = time.perf_counter_ns() - t_m0

            class LocalMiniLM:
                def __init__(self):
                    self.query_embed_ns: list[int] = []
                    self.batch_embed_ns: list[int] = []

                def embed(self, text, memory_action=None):
                    t = time.perf_counter_ns()
                    qi = QUERY_TEXTS.index(text)
                    if local_model is None:
                        val = qvectors[qi].copy()
                    else:
                        val = local_model.encode(
                            [text],
                            normalize_embeddings=True,
                            show_progress_bar=False,
                            convert_to_numpy=True,
                        )[0]
                        val = np.asarray(val, dtype=np.float32)
                    if float(np.max(np.abs(val - qvectors[qi]))) > 2e-5:
                        raise AssertionError("local query embedding differs from cached vector")
                    self.query_embed_ns.append(time.perf_counter_ns() - t)
                    return val.tolist()

                def embed_batch(self, texts, memory_action="search"):
                    t = time.perf_counter_ns()
                    if local_model is None:
                        vals = [qvectors[QUERY_TEXTS.index(t_)] for t_ in texts]
                    else:
                        vals = local_model.encode(
                            texts,
                            batch_size=32,
                            normalize_embeddings=True,
                            show_progress_bar=False,
                            convert_to_numpy=True,
                        )
                    self.batch_embed_ns.append(time.perf_counter_ns() - t)
                    return np.asarray(vals, dtype=np.float32).tolist()

            embedder = LocalMiniLM()
            from mem0 import Memory

            config = {
                "vector_store": {
                    "provider": "faiss",
                    "config": {
                        "collection_name": "phase2a-tail",
                        "path": str(Path(tmp) / "index"),
                        "distance_strategy": "cosine",
                        "embedding_model_dims": 384,
                    },
                },
                "history_db_path": str(Path(tmp) / "history.db"),
            }
            with (
                patch("mem0.memory.main.EmbedderFactory.create", return_value=embedder),
                patch("mem0.memory.main.LlmFactory.create", return_value=object()),
                patch("mem0.memory.main.VectorStoreFactory.create", return_value=store),
            ):
                t_mem0 = time.perf_counter_ns()
                real_mem = Memory.from_config(config)
                memory_init_ns = time.perf_counter_ns() - t_mem0

        def run_query(qi: int):
            if args.mode == "provider":
                return store.search(QUERY_TEXTS[qi], qvector_lists[qi], top_k=args.top_k, filters=filter_config)
            return real_mem.search(QUERY_TEXTS[qi], filters=filter_config, top_k=args.top_k, threshold=0.0)

        def check_payloads_match(raw_results, got_ids: list[str]) -> bool:
            if args.mode == "provider":
                for item, rid in zip(raw_results, got_ids):
                    idx = id_to_index[rid]
                    if item.payload != payloads[idx]:
                        return False
                return True
            hits = raw_results["results"]
            for item, rid in zip(hits, got_ids):
                idx = id_to_index[rid]
                expected_p = payloads[idx]
                if item.get("memory") != expected_p["data"]:
                    return False
                if item.get("user_id") != expected_p["user_id"]:
                    return False
                if item.get("agent_id") != expected_p["agent_id"]:
                    return False
                if item.get("run_id") != expected_p["run_id"]:
                    return False
                meta = item.get("metadata") or {}
                for mk in ("project", "category", "history", "payload_blob"):
                    if meta.get(mk) != expected_p[mk]:
                        return False
            return True

        # Clean baseline GC before warm-up/measurement
        gc.collect()
        if args.gc_mode == "disabled":
            gc.disable()

        # Warm-up (outside timed region)
        warmup_errors = 0
        for qi in warm_order:
            try:
                raw_w = run_query(qi)
                hits = raw_w if args.mode == "provider" else raw_w["results"]
                got_ids = [str(item.id if args.mode == "provider" else item["id"]) for item in hits]
                exp_idx, exp_scores = expected[qi]
                ok, _ = matches_exact_with_boundary_ties(
                    got_ids, exp_idx, exp_scores, ids, id_to_index, vectors, qvectors[qi], target, args.top_k
                )
                if not ok:
                    warmup_errors += 1
            except Exception:
                warmup_errors += 1
        if warmup_errors:
            raise RuntimeError(f"Warmup produced {warmup_errors} errors/oracle mismatches")

        if gc_cb is not None:
            gc.callbacks.append(gc_cb)

        gc_stats_before = gc.get_stats()
        embed_cursor = len(embedder.query_embed_ns) if embedder is not None else 0
        calls: list[dict] = []
        error_count = 0
        timeout_count = 0
        oracle_failures = 0
        payload_failures = 0
        score_failures = 0
        tie_count = 0
        exact_order_count = 0
        out_of_scope_calls = 0
        duplicate_calls = 0

        try:
            for call_i, qi in enumerate(timed_order):
                current_call_ref[0] = call_i
                err_str = None
                t0 = time.perf_counter_ns()
                try:
                    raw_res = run_query(qi)
                    elapsed_ns = time.perf_counter_ns() - t0
                except TimeoutError as exc:
                    elapsed_ns = time.perf_counter_ns() - t0
                    timeout_count += 1
                    error_count += 1
                    err_str = repr(exc)
                    raw_res = None
                except Exception as exc:
                    elapsed_ns = time.perf_counter_ns() - t0
                    error_count += 1
                    err_str = repr(exc)
                    raw_res = None

                if raw_res is None:
                    calls.append(
                        {
                            "call": call_i,
                            "query_id": qi,
                            "latency_ns": elapsed_ns,
                            "error": err_str,
                            "oracle_correct": False,
                            "payload_match": False,
                        }
                    )
                    continue

                hits = raw_res if args.mode == "provider" else raw_res["results"]
                if args.mode == "provider":
                    got_ids = [str(item.id) for item in hits]
                    got_scores = [float(item.score) for item in hits]
                else:
                    got_ids = [str(item["id"]) for item in hits]
                    got_scores = [float(item["score"]) for item in hits]

                exp_idx, exp_scores = expected[qi]
                wanted = [ids[i] for i in exp_idx]
                oracle_ok, tie_eq = matches_exact_with_boundary_ties(
                    got_ids, exp_idx, exp_scores, ids, id_to_index, vectors, qvectors[qi], target, args.top_k
                )
                payload_ok = check_payloads_match(raw_res, got_ids)
                score_delta = (
                    max((abs(a - b) for a, b in zip(got_scores, exp_scores)), default=0.0)
                    if args.mode == "provider"
                    else None
                )
                score_ok = score_delta is None or score_delta <= 2e-5
                out_of_scope = any(not target[id_to_index[i]] for i in got_ids)
                dup_cnt = len(got_ids) - len(set(got_ids))

                if not oracle_ok:
                    oracle_failures += 1
                if not payload_ok:
                    payload_failures += 1
                if not score_ok:
                    score_failures += 1
                if got_ids == wanted:
                    exact_order_count += 1
                elif tie_eq:
                    tie_count += 1
                if out_of_scope:
                    out_of_scope_calls += 1
                if dup_cnt:
                    duplicate_calls += 1

                calls.append(
                    {
                        "call": call_i,
                        "query_id": qi,
                        "latency_ns": elapsed_ns,
                        "result_count": len(got_ids),
                        "exact_order": got_ids == wanted,
                        "tie_equivalent": tie_eq,
                        "oracle_correct": oracle_ok,
                        "payload_match": payload_ok,
                        "score_max_abs_delta": score_delta,
                        "score_ok": score_ok,
                        "out_of_scope": out_of_scope,
                        "duplicate_count": dup_cnt,
                    }
                )
        finally:
            if gc_cb is not None and gc_cb in gc.callbacks:
                gc.callbacks.remove(gc_cb)
            gc_stats_after = gc.get_stats()
            if args.gc_mode == "disabled":
                gc.enable()

        embed_ns = embedder.query_embed_ns[embed_cursor:] if embedder is not None else []
        rss_after_search = rss_kib()
        peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    end_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    telemetry_end = read_cpu_telemetry()

    gc_delta = [
        {
            "gen": i,
            "collections": gc_stats_after[i]["collections"] - gc_stats_before[i]["collections"],
            "collected": gc_stats_after[i]["collected"] - gc_stats_before[i]["collected"],
            "uncollectable": gc_stats_after[i]["uncollectable"] - gc_stats_before[i]["uncollectable"],
        }
        for i in range(len(gc_stats_before))
    ]

    output = {
        "phase": args.phase_label,
        "variant": variant,
        "mode": args.mode,
        "size": args.size,
        "layout": args.layout,
        "filter_mode": args.filter_mode,
        "filter": filter_config,
        "eligible_count": int(target.sum()),
        "top_k": args.top_k,
        "run": args.run,
        "execution_order_slot": args.order_slot,
        "rounds": args.rounds,
        "warmup_calls": len(warm_order),
        "timed_calls": len(calls),
        "schedule_seed": schedule_seed,
        "gc_mode": args.gc_mode,
        "track_gc": args.track_gc,
        "gc_enabled_initial": gc_enabled_initial,
        "gc_thresholds": gc_thresholds_initial,
        "gc_delta": gc_delta,
        "gc_events": gc_events if args.track_gc else None,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "python": sys.version,
        "platform": platform.platform(),
        "threads": thread_conf,
        "source_sha256": source_sha256,
        "source_file": str(source_file),
        "artifact_manifest_sha256": hashlib.sha256(PROVENANCE_PATH.read_bytes()).hexdigest(),
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "device": "cpu",
            "local_inference_in_timing": args.mode == "mem0-real",
            "model_load_ns_excluded": model_load_ns,
        },
        "backend_init_ns_excluded": backend_init_ns,
        "index_insert_ns_excluded": index_insert_ns,
        "memory_object_init_ns_excluded": memory_init_ns,
        "rss_before_init_kib": rss_before_init,
        "rss_after_init_kib": rss_after_init,
        "rss_after_insert_kib": rss_after_insert,
        "rss_after_search_kib": rss_after_search,
        "peak_process_rss_kib": peak_rss_kib,
        "telemetry_start": telemetry_start,
        "telemetry_end": telemetry_end,
        "timing_boundary": (
            "FAISS.search only; query vector list prepared before timer; verification and extraction after timer"
            if args.mode == "provider"
            else "Memory.search public call including CPU all-MiniLM query inference and Mem0 formatting; verification after timer"
        ),
        "correctness_summary": {
            "error_count": error_count,
            "timeout_count": timeout_count,
            "oracle_failures": oracle_failures,
            "payload_failures": payload_failures,
            "score_failures": score_failures,
            "exact_order_count": exact_order_count,
            "tie_equivalent_count": tie_count,
            "out_of_scope_calls": out_of_scope_calls,
            "duplicate_calls": duplicate_calls,
        },
        "query_embedding_latencies_ns": embed_ns,
        "calls": calls,
    }
    out_path.write_text(json.dumps(output) + "\n")
    lats_ms = sorted(c["latency_ns"] / 1e6 for c in calls)
    n = len(lats_ms)
    print(
        json.dumps(
            {
                "output": str(out_path),
                "variant": variant,
                "mode": args.mode,
                "size": args.size,
                "layout": args.layout,
                "filter_mode": args.filter_mode,
                "run": args.run,
                "gc_mode": args.gc_mode,
                "n": n,
                "p50_ms": round(float(np.percentile(lats_ms, 50)), 4),
                "p95_ms": round(float(np.percentile(lats_ms, 95)), 4),
                "p99_ms": round(float(np.percentile(lats_ms, 99)), 4),
                "max_ms": round(lats_ms[-1], 4),
                "gc_gen0_delta": gc_delta[0]["collections"] if gc_delta else None,
                "gc_gen2_delta": gc_delta[2]["collections"] if len(gc_delta) > 2 else None,
                "errors": error_count,
                "oracle_failures": oracle_failures,
                "payload_failures": payload_failures,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("provider", "mem0-real", "mem0-cached"))
    parser.add_argument("--size", type=int, choices=(1000, 10000), required=True)
    parser.add_argument("--layout", choices=("natural", "adversarial"), required=True)
    parser.add_argument("--filter-mode", choices=("scope", "none"), default="scope")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--order-slot", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--warmup-calls", type=int, default=20)
    parser.add_argument("--seed-base", type=int, default=20260201)
    parser.add_argument("--gc-mode", choices=("default", "disabled"), default="default")
    parser.add_argument("--track-gc", action="store_true")
    parser.add_argument("--expected-variant", choices=("pr7103", "lazy"))
    parser.add_argument("--phase-label", default="phase2a-tail-latency")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
