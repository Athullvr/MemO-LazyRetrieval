"""Phase 2B performance-boundary benchmark runner for MemO-LazyRetrieval.

Reuses the verified Phase 1C-G synthetic corpus, embeddings, Mem0 pinned commit
variants B (reconstructed PR #7103) and C (lazy materialization), and
independent filtered NumPy oracle.

Supports:
- Stage A: filter selectivity (0%, 0.1%, 1%, 10%, 50%, 100% nonempty filter vs unfiltered)
- Stage B: top-k sensitivity (1, 10, 50, 100) including insufficient-match (< top_k) cases
- Stage C: payload sensitivity (uniform blob bytes 0/128/1024/4096, plus shallow-copy
           top-level key count 4/16/64 and nested-object structure)
- Stage D: Memory.search boundary validation with real local CPU MiniLM embeddings

All oracle checks (IDs, order/ties, scores, payload equality, returned counts,
filter compliance, duplicates) run strictly OUTSIDE the perf_counter_ns() timer.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments/phase2a"))
import run_tail_latency as rtl

EXPECTED_SOURCE_SHA256 = rtl.EXPECTED_SOURCE_SHA256
DATA_ROOT = Path("/tmp/memorybench-1cg")
PROVENANCE_PATH = REPO_ROOT / "results/phase1c/1cg-provenance.json"


def build_target_mask(
    vectors: np.ndarray,
    qvectors: np.ndarray,
    existing_masks: dict[str, np.ndarray],
    eligibility_pct: float,
    layout: str,
    size: int = 10000,
) -> np.ndarray:
    """Deterministic eligibility mask for any selectivity level."""
    if eligibility_pct == 0.0:
        return np.zeros(size, dtype=bool)
    if eligibility_pct == 100.0:
        return np.ones(size, dtype=bool)
    if eligibility_pct == 10.0 and layout in existing_masks:
        return existing_masks[layout].copy()
    k_elig = int(round(size * eligibility_pct / 100.0))
    if layout == "natural":
        seed = 20260300 + int(round(eligibility_pct * 1000)) + size
        rng = np.random.default_rng(seed)
        mask = np.zeros(size, dtype=bool)
        mask[rng.choice(size, size=k_elig, replace=False)] = True
        return mask
    # adversarial: lowest max cosine similarity to query workload (same rule as 1C-G)
    score_matrix = qvectors @ vectors[:size].T
    max_sim = score_matrix.max(axis=0)
    mask = np.zeros(size, dtype=bool)
    mask[np.argsort(max_sim, kind="stable")[:k_elig]] = True
    return mask


def build_payloads(
    records: list[dict],
    scope_target: np.ndarray,
    payload_mode: str,
    payload_bytes: int,
    payload_keys: int,
    nested_bytes: int,
) -> list[dict]:
    """Construct payloads separating byte size from top-level key count & nesting."""
    payloads = []
    if payload_mode == "default":
        return rtl.make_payloads(records, scope_target)
    if payload_mode == "uniform-bytes":
        blob = "z" * payload_bytes
        for row, target in zip(records, scope_target):
            payloads.append(
                {
                    "user_id": "target" if target else f"user-{int(row['id'][-1], 16) % 9}",
                    "agent_id": row["agent_id"],
                    "run_id": row["run_id"],
                    "project": row["project"],
                    "category": row["category"],
                    "data": row["text"],
                    "history": {"record_kind": row["category"], "source": "synthetic", "flags": ["stable-id", "local"]},
                    "payload_blob": blob,
                }
            )
        return payloads
    if payload_mode == "keys":
        # Fixed base keys: user_id, data, agent_id, run_id (4 keys), plus extra top-level keys
        extra_count = max(0, payload_keys - 4)
        nested_payload = {"blob": "n" * nested_bytes, "tag": "nested"} if nested_bytes > 0 else None
        for i, (row, target) in enumerate(zip(records, scope_target)):
            p = {
                "user_id": "target" if target else f"user-{int(row['id'][-1], 16) % 9}",
                "data": row["text"],
                "agent_id": row["agent_id"],
                "run_id": row["run_id"],
            }
            for ek in range(extra_count):
                if ek == 0 and nested_payload is not None:
                    p["nested_obj"] = nested_payload
                else:
                    p[f"k{ek:02d}"] = ek
            payloads.append(p)
        return payloads
    raise ValueError(f"Unknown payload_mode: {payload_mode}")


def exact_expected_general(
    vectors: np.ndarray,
    qvectors: np.ndarray,
    target_mask: np.ndarray,
    top_k: int,
    min_score: float | None = None,
):
    result = []
    eligible = np.flatnonzero(target_mask)
    for q in qvectors:
        if len(eligible) == 0:
            result.append(([], []))
            continue
        sims = vectors @ q
        cand = eligible
        if min_score is not None:
            cand = cand[sims[cand] >= min_score]
        if len(cand) == 0:
            result.append(([], []))
            continue
        k_eff = min(top_k, len(cand))
        order = cand[np.argsort(-sims[cand], kind="stable")[:k_eff]]
        result.append((order.tolist(), sims[order].astype(float).tolist()))
    return result


def check_oracle(
    got_ids: list[str],
    exp_idx: list[int],
    exp_scores: list[float],
    ids: list[str],
    id_to_index: dict[str, int],
    vectors: np.ndarray,
    qvec: np.ndarray,
    target_mask: np.ndarray,
    top_k: int,
    tie_tol: float = 1e-6,
) -> tuple[bool, bool]:
    """Verify IDs/order against exact NumPy oracle allowing float32 tie swaps (<= 1e-6)."""
    wanted = [ids[i] for i in exp_idx]
    expected_count = len(exp_idx)
    if expected_count == 0:
        return len(got_ids) == 0, False
    if got_ids == wanted:
        return True, False
    if len(got_ids) != expected_count or len(set(got_ids)) != len(got_ids):
        return False, False
    try:
        got_indices = [id_to_index[value] for value in got_ids]
    except KeyError:
        return False, False
    if not all(target_mask[i] for i in got_indices):
        return False, False
    expected_set = set(exp_idx)
    got_set = set(got_indices)
    if got_set == expected_set:
        actual = vectors[got_indices] @ qvec
        ok = all(abs(float(a) - float(b)) <= tie_tol for a, b in zip(actual, exp_scores))
        return ok, ok
    if not exp_idx:
        return False, False
    boundary = float(exp_scores[-1])
    sims = vectors @ qvec
    tie_set = set(np.flatnonzero(np.abs(sims - boundary) <= tie_tol).tolist())
    tie_set &= set(np.flatnonzero(target_mask).tolist())
    ok = (
        got_set - expected_set <= tie_set
        and expected_set - got_set <= tie_set
        and len(got_set) == len(expected_set)
    )
    return ok, ok


def run_benchmark(args: argparse.Namespace) -> None:
    out_path = Path(args.output)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _, records, vectors, qvectors, existing_masks = rtl.load_artifacts(DATA_ROOT, args.size)
    scope_target = build_target_mask(vectors, qvectors, existing_masks, args.eligibility_pct, args.layout, args.size)
    effective_target = scope_target if args.filter_mode == "scope" else np.ones(args.size, dtype=bool)
    filter_config = {"user_id": "target"} if args.filter_mode == "scope" else None
    payloads = build_payloads(
        records, scope_target, args.payload_mode, args.payload_bytes, args.payload_keys, args.nested_bytes
    )
    ids = [r["id"] for r in records]
    id_to_index = {v: i for i, v in enumerate(ids)}
    qvector_lists = [v.tolist() for v in qvectors]
    # Mem0 Memory.search enforces 0 <= threshold <= 1; we call it with threshold=0.0.
    min_score = 0.0 if args.mode == "mem0-real" else None
    expected = exact_expected_general(vectors, qvectors, effective_target, args.top_k, min_score=min_score)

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

    schedule_seed = args.seed_base + args.run * 1000 + args.size + args.top_k * 7
    schedule_rng = np.random.default_rng(schedule_seed)
    schedule = [schedule_rng.permutation(len(rtl.QUERY_TEXTS)).tolist() for _ in range(args.rounds)]
    timed_order = [qi for grp in schedule for qi in grp]
    warm_order = [i % len(rtl.QUERY_TEXTS) for i in range(args.warmup_calls)]

    telemetry_start = rtl.read_cpu_telemetry()
    start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    with (
        tempfile.TemporaryDirectory(prefix="phase2b-", dir="/tmp") as tmp,
        patch.object(socket.socket, "connect", rtl.deny_network),
        patch.object(socket.socket, "connect_ex", rtl.deny_network),
    ):
        from mem0.vector_stores.faiss import FAISS

        t_init0 = time.perf_counter_ns()
        store = FAISS(
            collection_name="phase2b-boundary",
            path=str(Path(tmp) / "index"),
            distance_strategy="cosine",
            embedding_model_dims=384,
        )
        backend_init_ns = time.perf_counter_ns() - t_init0

        t_ins0 = time.perf_counter_ns()
        store.insert(vectors.tolist(), payloads, ids)
        index_insert_ns = time.perf_counter_ns() - t_ins0

        real_mem = None
        model_load_ns = None
        if args.mode == "mem0-real":
            import torch

            torch.set_num_threads(1)
            t_m0 = time.perf_counter_ns()
            local_model = rtl.model_instance()
            model_load_ns = time.perf_counter_ns() - t_m0

            class LocalMiniLM:
                def embed(self, text, memory_action=None):
                    qi = rtl.QUERY_TEXTS.index(text)
                    val = local_model.encode(
                        [text], normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
                    )[0]
                    val = np.asarray(val, dtype=np.float32)
                    if float(np.max(np.abs(val - qvectors[qi]))) > 2e-5:
                        raise AssertionError("local query embedding differs from cached vector")
                    return val.tolist()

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
                        "collection_name": "phase2b-boundary",
                        "path": str(Path(tmp) / "index"),
                        "distance_strategy": "cosine",
                        "embedding_model_dims": 384,
                    },
                },
                "history_db_path": str(Path(tmp) / "history.db"),
            }
            with (
                patch("mem0.memory.main.EmbedderFactory.create", return_value=LocalMiniLM()),
                patch("mem0.memory.main.LlmFactory.create", return_value=object()),
                patch("mem0.memory.main.VectorStoreFactory.create", return_value=store),
            ):
                real_mem = Memory.from_config(config)

        def run_query(qi: int):
            if args.mode == "provider":
                return store.search(rtl.QUERY_TEXTS[qi], qvector_lists[qi], top_k=args.top_k, filters=filter_config)
            return real_mem.search(rtl.QUERY_TEXTS[qi], filters=filter_config, top_k=args.top_k, threshold=0.0)

        def check_payloads(raw_res, got_ids: list[str]) -> bool:
            if args.mode == "provider":
                return all(item.payload == payloads[id_to_index[rid]] for item, rid in zip(raw_res, got_ids))
            for item, rid in zip(raw_res["results"], got_ids):
                ep = payloads[id_to_index[rid]]
                if item.get("memory") != ep["data"] or item.get("user_id") != ep["user_id"]:
                    return False
                if item.get("agent_id") != ep["agent_id"] or item.get("run_id") != ep["run_id"]:
                    return False
                meta = item.get("metadata") or {}
                for mk in ep:
                    if mk in ("data", "user_id", "agent_id", "run_id"):
                        continue
                    if meta.get(mk) != ep[mk]:
                        return False
            return True

        gc.collect()
        for qi in warm_order:
            raw_w = run_query(qi)
            hits = raw_w if args.mode == "provider" else raw_w["results"]
            got_ids = [str(item.id if args.mode == "provider" else item["id"]) for item in hits]
            exp_idx, exp_scores = expected[qi]
            ok, _ = check_oracle(got_ids, exp_idx, exp_scores, ids, id_to_index, vectors, qvectors[qi], effective_target, args.top_k)
            if not ok:
                raise RuntimeError(f"Warmup oracle mismatch q={qi} got={len(got_ids)} exp={len(exp_idx)}")

        gc_before = gc.get_stats()
        lat_ns_list: list[int] = []
        qids_list: list[int] = []
        counts_list: list[int] = []
        error_count = timeout_count = oracle_failures = payload_failures = score_failures = 0
        exact_order_count = tie_count = out_of_scope_calls = duplicate_calls = 0

        for call_i, qi in enumerate(timed_order):
            qids_list.append(qi)
            t0 = time.perf_counter_ns()
            try:
                raw_res = run_query(qi)
                elapsed_ns = time.perf_counter_ns() - t0
            except TimeoutError:
                elapsed_ns = time.perf_counter_ns() - t0
                lat_ns_list.append(elapsed_ns)
                counts_list.append(-1)
                timeout_count += 1
                error_count += 1
                continue
            except Exception:
                elapsed_ns = time.perf_counter_ns() - t0
                lat_ns_list.append(elapsed_ns)
                counts_list.append(-1)
                error_count += 1
                continue

            lat_ns_list.append(elapsed_ns)
            hits = raw_res if args.mode == "provider" else raw_res["results"]
            got_ids = [str(item.id if args.mode == "provider" else item["id"]) for item in hits]
            got_scores = [float(item.score if args.mode == "provider" else item["score"]) for item in hits]
            counts_list.append(len(got_ids))

            exp_idx, exp_scores = expected[qi]
            wanted = [ids[i] for i in exp_idx]
            ok, tie_eq = check_oracle(
                got_ids, exp_idx, exp_scores, ids, id_to_index, vectors, qvectors[qi], effective_target, args.top_k
            )
            p_ok = check_payloads(raw_res, got_ids)
            s_delta = max((abs(a - b) for a, b in zip(got_scores, exp_scores)), default=0.0) if args.mode == "provider" else None
            s_ok = s_delta is None or s_delta <= 2e-5
            oos = any(not effective_target[id_to_index[i]] for i in got_ids)
            dups = len(got_ids) - len(set(got_ids))

            if not ok:
                oracle_failures += 1
            if not p_ok:
                payload_failures += 1
            if not s_ok:
                score_failures += 1
            if got_ids == wanted:
                exact_order_count += 1
            elif tie_eq:
                tie_count += 1
            if oos:
                out_of_scope_calls += 1
            if dups:
                duplicate_calls += 1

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

    output = {
        "phase": "phase2b-performance-boundaries",
        "stage": args.stage,
        "config_id": args.config_id,
        "variant": variant,
        "mode": args.mode,
        "size": args.size,
        "eligibility_pct": args.eligibility_pct,
        "eligible_count": int(effective_target.sum()),
        "layout": args.layout,
        "filter_mode": args.filter_mode,
        "top_k": args.top_k,
        "payload_mode": args.payload_mode,
        "payload_bytes": args.payload_bytes,
        "payload_keys": len(payloads[0]),
        "nested_bytes": args.nested_bytes,
        "run": args.run,
        "execution_order_slot": args.order_slot,
        "rounds": args.rounds,
        "warmup_calls": len(warm_order),
        "timed_calls": len(lat_ns_list),
        "schedule_seed": schedule_seed,
        "gc_delta": gc_delta,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "python": sys.version,
        "platform": platform.platform(),
        "source_sha256": source_sha256,
        "artifact_manifest_sha256": hashlib.sha256(PROVENANCE_PATH.read_bytes()).hexdigest(),
        "model_load_ns_excluded": model_load_ns,
        "backend_init_ns_excluded": backend_init_ns,
        "index_insert_ns_excluded": index_insert_ns,
        "peak_process_rss_kib": peak_rss_kib,
        "telemetry_start": telemetry_start,
        "telemetry_end": telemetry_end,
        "returned_count_min": min(counts_list) if counts_list else 0,
        "returned_count_max": max(counts_list) if counts_list else 0,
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
        "query_ids": qids_list,
        "returned_counts": counts_list,
        "latency_ns": lat_ns_list,
    }
    out_path.write_text(json.dumps(output) + "\n")
    lats_ms = np.asarray(lat_ns_list, dtype=np.float64) / 1e6
    print(
        json.dumps(
            {
                "config_id": args.config_id,
                "variant": variant,
                "run": args.run,
                "n": len(lats_ms),
                "p50_ms": round(float(np.percentile(lats_ms, 50)), 4),
                "p95_ms": round(float(np.percentile(lats_ms, 95)), 4),
                "p99_ms": round(float(np.percentile(lats_ms, 99)), 4),
                "gc2": gc_delta[2]["collections"],
                "ret_min": output["returned_count_min"],
                "ret_max": output["returned_count_max"],
                "err": error_count,
                "ofail": oracle_failures,
                "pfail": payload_failures,
            }
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("provider", "mem0-real"))
    p.add_argument("--stage", required=True)
    p.add_argument("--config-id", required=True)
    p.add_argument("--size", type=int, default=10000)
    p.add_argument("--eligibility-pct", type=float, default=10.0)
    p.add_argument("--layout", choices=("natural", "adversarial"), default="natural")
    p.add_argument("--filter-mode", choices=("scope", "none"), default="scope")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--payload-mode", choices=("default", "uniform-bytes", "keys"), default="default")
    p.add_argument("--payload-bytes", type=int, default=0)
    p.add_argument("--payload-keys", type=int, default=8)
    p.add_argument("--nested-bytes", type=int, default=0)
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--order-slot", type=int, default=0)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--warmup-calls", type=int, default=20)
    p.add_argument("--seed-base", type=int, default=20260301)
    p.add_argument("--expected-variant", choices=("pr7103", "lazy"))
    p.add_argument("--output", required=True)
    run_benchmark(p.parse_args())


if __name__ == "__main__":
    main()
