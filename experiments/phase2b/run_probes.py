"""Separate Phase 2B allocation, shallow-copy, and candidate-inspection probes.

Measures per-query (strictly separate from primary timing runs):
- tracemalloc current & peak Python allocations
- native faiss.IndexFlatIP.search elapsed time
- candidate inspections (loop iterations in Python)
- _apply_filters predicate evaluations
- payload.copy() shallow copies
- OutputData Pydantic constructions
- returned result counts
- per-query 10th/kth eligible rank (scan depth)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "results/phase2b/probes.json"
MEM0_B = Path("/tmp/phase2a-mem0-b")
MEM0_C = Path("/tmp/phase2a-mem0-c")


def run_single_probe(mem0_path: Path, cfg: dict) -> dict:
    code = f"""
import gc, hashlib, json, sys, tempfile, time, tracemalloc
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, {str(REPO_ROOT / "experiments/phase2a")!r})
sys.path.insert(0, {str(REPO_ROOT / "experiments/phase2b")!r})
import run_tail_latency as rtl
import run_boundary as rb
import mem0.vector_stores.faiss as fm
from mem0.vector_stores.faiss import FAISS, OutputData

cfg = {cfg!r}
_, records, vectors, qvectors, existing_masks = rtl.load_artifacts(Path('/tmp/memorybench-1cg'), cfg['size'])
scope_target = rb.build_target_mask(vectors, qvectors, existing_masks, cfg['eligibility_pct'], cfg['layout'], cfg['size'])
filter_cfg = {{'user_id': 'target'}} if cfg['filter_mode'] == 'scope' else None
payloads = rb.build_payloads(records, scope_target, cfg['payload_mode'], cfg['payload_bytes'], cfg['payload_keys'], cfg['nested_bytes'])
ids = [r['id'] for r in records]
qlists = [v.tolist() for v in qvectors]

source_bytes = Path(fm.__file__).read_bytes()
variant = 'lazy' if b"# Preserve PR #7103's full-index candidate ranking" in source_bytes else 'pr7103'

class CountingDict(dict):
    pass

with tempfile.TemporaryDirectory(prefix='p2b-probe-', dir='/tmp') as tmp:
    store = FAISS(collection_name='probe', path=str(Path(tmp)/'idx'),
                  distance_strategy='cosine', embedding_model_dims=384)
    store.insert(vectors.tolist(), payloads, ids)

    # Wrap docstore dicts with a copy counter strictly for probe counts
    copy_count = [0]
    class TrackedDict(dict):
        def copy(self):
            copy_count[0] += 1
            return super().copy()
    store.docstore = {{k: TrackedDict(v) for k, v in store.docstore.items()}}

    orig_search = store.index.search
    orig_apply = store._apply_filters
    orig_od = OutputData

    stats = {{'faiss_ns': 0, 'candidates_returned': 0, 'apply_calls': 0, 'od_calls': 0}}
    def reset_s():
        stats.update({{'faiss_ns': 0, 'candidates_returned': 0, 'apply_calls': 0, 'od_calls': 0}})
        copy_count[0] = 0

    def wrap_search(vecs, k):
        t0 = time.perf_counter_ns()
        sc, ix = orig_search(vecs, k)
        stats['faiss_ns'] += time.perf_counter_ns() - t0
        stats['candidates_returned'] = int(ix.shape[1])
        return sc, ix

    def wrap_apply(payload, filters):
        stats['apply_calls'] += 1
        return orig_apply(payload, filters)

    def wrap_od(*a, **kw):
        stats['od_calls'] += 1
        return orig_od(*a, **kw)

    store.index.search = wrap_search
    store._apply_filters = wrap_apply

    # Warm-up query 0 (unmeasured)
    store.search(rtl.QUERY_TEXTS[0], qlists[0], top_k=cfg['top_k'], filters=filter_cfg)

    # Measure counts + native faiss time across all 20 queries
    per_q = []
    with patch.object(fm, 'OutputData', side_effect=wrap_od):
        for qi in range(20):
            reset_s()
            res = store.search(rtl.QUERY_TEXTS[qi], qlists[qi], top_k=cfg['top_k'], filters=filter_cfg)
            per_q.append({{
                'query_id': qi,
                'faiss_candidates_returned': stats['candidates_returned'],
                'faiss_search_ms': stats['faiss_ns'] / 1e6,
                'apply_filter_calls': stats['apply_calls'],
                'payload_copies': copy_count[0],
                'output_data_constructions': stats['od_calls'],
                'returned_count': len(res),
            }})

    # Separate tracemalloc peak Python allocation on query 0 (no mocks/wraps!)
    store.index.search = orig_search
    store._apply_filters = orig_apply
    store.docstore = {{k: dict(v) for k, v in store.docstore.items()}}
    gc.collect()
    tracemalloc.start()
    res0 = store.search(rtl.QUERY_TEXTS[0], qlists[0], top_k=cfg['top_k'], filters=filter_cfg)
    tm_cur, tm_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(json.dumps({{
        'config_id': cfg['config_id'],
        'stage': cfg['stage'],
        'variant': variant,
        'payload_keys': len(payloads[0]),
        'candidates_returned_median': float(np.median([x['faiss_candidates_returned'] for x in per_q])),
        'faiss_search_ms_median': float(np.median([x['faiss_search_ms'] for x in per_q])),
        'apply_filter_calls_median': float(np.median([x['apply_filter_calls'] for x in per_q])),
        'apply_filter_calls_min': int(min(x['apply_filter_calls'] for x in per_q)),
        'apply_filter_calls_max': int(max(x['apply_filter_calls'] for x in per_q)),
        'payload_copies_median': float(np.median([x['payload_copies'] for x in per_q])),
        'output_data_constructions_median': float(np.median([x['output_data_constructions'] for x in per_q])),
        'returned_count_median': float(np.median([x['returned_count'] for x in per_q])),
        'tracemalloc_q0_current_bytes': int(tm_cur),
        'tracemalloc_q0_peak_bytes': int(tm_peak),
        'tracemalloc_q0_returned': len(res0),
    }}))
"""
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "MEM0_TELEMETRY": "false",
            "HF_HUB_OFFLINE": "1",
            "MEM0_DIR": "/tmp/phase2a-mem0-state",
            "PYTHONPATH": str(mem0_path),
        }
    )
    proc = subprocess.run(
        ["/tmp/phase2a-venv/bin/python", "-c", code], env=env, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Probe failed ({cfg['config_id']}, rc={proc.returncode}):\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main():
    from run_phase2b_suite import build_screening_configs

    configs = build_screening_configs()
    out = []
    for i, cfg in enumerate(configs, 1):
        for mpath in (MEM0_B, MEM0_C):
            res = run_single_probe(mpath, cfg)
            out.append(res)
            print(
                f"[{i}/{len(configs)}] {cfg['config_id']:30s} {res['variant']:6s} | "
                f"flt={res['apply_filter_calls_median']:6.0f} cp={res['payload_copies_median']:6.0f} "
                f"od={res['output_data_constructions_median']:6.0f} ret={res['returned_count_median']:3.0f} "
                f"peak={res['tracemalloc_q0_peak_bytes']:9,d} B",
                flush=True,
            )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "probes": out}, indent=2) + "\n")
    print(f"Wrote {OUT_PATH} ({len(out)} probes)", flush=True)


if __name__ == "__main__":
    main()
