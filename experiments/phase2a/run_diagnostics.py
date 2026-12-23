"""Stage-level micro-diagnosis & query-level rank correlation for Phase 2A.

Runs separately from primary timing measurements so instrumentation never
contaminates the primary benchmark distributions.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_tail_latency as rtl

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "results/phase2a/stage_diagnostics.json"


def profile_stages(mem0_path: Path, size: int, layout: str, rounds: int = 5) -> dict:
    """Instrument native index.search, predicate check, payload.copy, and OutputData."""
    import subprocess

    code = f"""
import gc, hashlib, json, os, sys, tempfile, time
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
import run_tail_latency as rtl
import mem0.vector_stores.faiss as fm
from mem0.vector_stores.faiss import FAISS
from mem0.vector_stores.faiss import FAISS, OutputData

manifest, records, vectors, qvectors, masks = rtl.load_artifacts(Path('/tmp/memorybench-1cg'), {size})
scope_target = masks[{layout!r}]
payloads = rtl.make_payloads(records, scope_target)
ids = [r['id'] for r in records]
qlists = [v.tolist() for v in qvectors]

source_bytes = Path(fm.__file__).read_bytes()
variant = 'lazy' if b"# Preserve PR #7103's full-index candidate ranking" in source_bytes else 'pr7103'

with tempfile.TemporaryDirectory(prefix='p2a-stage-', dir='/tmp') as tmp:
    store = FAISS(collection_name='stage', path=str(Path(tmp)/'idx'),
                  distance_strategy='cosine', embedding_model_dims=384)
    store.insert(vectors.tolist(), payloads, ids)

    orig_search = store.index.search
    orig_apply = store._apply_filters
    orig_parse = store._parse_output
    orig_output_data = OutputData

    counters = {{}}
    def reset_c():
        counters.clear()
        counters.update({{
            'faiss_search_ns': 0,
            'apply_filter_ns': 0,
            'apply_filter_calls': 0,
            'parse_output_ns': 0,
            'output_data_calls': 0,
            'payload_copy_calls': 0,
        }})

    def wrap_search(*a, **kw):
        t0 = time.perf_counter_ns()
        r = orig_search(*a, **kw)
        counters['faiss_search_ns'] += time.perf_counter_ns() - t0
        return r

    def wrap_apply(payload, filters):
        t0 = time.perf_counter_ns()
        r = orig_apply(payload, filters)
        counters['apply_filter_ns'] += time.perf_counter_ns() - t0
        counters['apply_filter_calls'] += 1
        return r

    def wrap_parse(*a, **kw):
        t0 = time.perf_counter_ns()
        r = orig_parse(*a, **kw)
        counters['parse_output_ns'] += time.perf_counter_ns() - t0
        return r

    def wrap_od(*a, **kw):
        counters['output_data_calls'] += 1
        return orig_output_data(*a, **kw)

    store.index.search = wrap_search
    store._apply_filters = wrap_apply
    store._parse_output = wrap_parse

    # Warm-up
    reset_c()
    for qi in range(20):
        store.search(rtl.QUERY_TEXTS[qi], qlists[qi], top_k=10, filters={{'user_id': 'target'}})

    # Per-query measurements with stage timers & GC callback
    rows = []
    gc.collect()
    gc_hits = []
    cur = [-1]
    def gccb(phase, info):
        if phase == 'stop':
            gc_hits.append((cur[0], info.get('generation'), info.get('collected')))
    gc.callbacks.append(gccb)

    try:
        with patch.object(fm, 'OutputData', side_effect=wrap_od):
            idx = 0
            for rnd in range({rounds}):
                for qi in range(20):
                    cur[0] = idx
                    reset_c()
                    t0 = time.perf_counter_ns()
                    res = store.search(rtl.QUERY_TEXTS[qi], qlists[qi], top_k=10, filters={{'user_id': 'target'}})
                    total_ns = time.perf_counter_ns() - t0
                    rows.append({{
                        'call': idx, 'query_id': qi, 'total_ns': total_ns,
                        'faiss_search_ns': counters['faiss_search_ns'],
                        'apply_filter_ns': counters['apply_filter_ns'],
                        'apply_filter_calls': counters['apply_filter_calls'],
                        'parse_output_ns': counters['parse_output_ns'],
                        'output_data_calls': counters['output_data_calls'],
                        'gc_during': [g for g in gc_hits if g[0] == idx],
                        'returned': len(res),
                    }})
                    idx += 1
    finally:
        gc.callbacks.remove(gccb)

    # Also compute per-query position of 10th eligible record (scan depth)
    depths = []
    for qi, q in enumerate(qvectors):
        sims = vectors @ q
        order = np.argsort(-sims, kind='stable')
        elig_pos = np.flatnonzero(scope_target[order])
        depths.append(int(elig_pos[9]) + 1 if len(elig_pos) >= 10 else int(len(order)))

    print(json.dumps({{
        'variant': variant,
        'size': {size},
        'layout': {layout!r},
        'source_sha256': hashlib.sha256(source_bytes).hexdigest(),
        'tenth_eligible_rank_by_query': depths,
        'rows': rows,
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
        raise RuntimeError(f"stage profile failed rc={proc.returncode}:\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main():
    results = []
    for size in (10000,):
        for layout in ("natural", "adversarial"):
            for mpath in (Path("/tmp/phase2a-mem0-b"), Path("/tmp/phase2a-mem0-c")):
                print(f"Profiling stages: {mpath.name} size={size} layout={layout}", flush=True)
                results.append(profile_stages(mpath, size, layout, rounds=5))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "profiles": results}, indent=2) + "\n")
    print(f"Wrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
