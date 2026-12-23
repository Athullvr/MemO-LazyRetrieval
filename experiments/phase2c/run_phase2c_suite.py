"""Sequential, counterbalanced orchestrator for Phase 2C concurrent benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "experiments/phase2c/run_concurrent.py"
OUT_DIR = REPO_ROOT / "results/phase2c"
MEM0_B = Path("/tmp/phase2a-mem0-b")
MEM0_C = Path("/tmp/phase2a-mem0-c")


def run_one(py: str, mode: str, wl: str, conc: int, reqs: int, vl: str, mpath: Path, run_idx: int, slot: int, out_file: Path) -> dict:
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "MEM0_TELEMETRY": "false",
            "HF_HUB_OFFLINE": "1",
            "MEM0_DIR": "/tmp/p2c-mem0-state",
            "PYTHONPATH": str(mpath),
        }
    )
    cmd = [
        py, str(RUNNER), mode,
        "--workload", wl,
        "--concurrency", str(conc),
        "--total-requests", str(reqs),
        "--run", str(run_idx),
        "--order-slot", str(slot),
        "--expected-variant", vl,
        "--output", str(out_file),
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    wall = round(time.monotonic() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed {out_file.name} rc={proc.returncode}:\n{proc.stderr}")
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    res["wall_s"] = wall
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=("pilot", "provider", "mem0-real", "all"))
    p.add_argument("--python", default="/tmp/phase2a-venv/bin/python")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--provider-reqs", type=int, default=320)
    p.add_argument("--mem0-reqs", type=int, default=160)
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    jobs = []
    if args.suite == "pilot":
        for mode, wl, c, reqs in [
            ("provider", "nat10", 8, 160),
            ("mem0-real", "nat10", 1, 80),
            ("mem0-real", "nat10", 8, 80),
            ("mem0-real", "nat10", 16, 80),
        ]:
            for slot, (vl, sv, mp) in enumerate((("pr7103", "b", MEM0_B), ("lazy", "c", MEM0_C))):
                jobs.append(("pilot", mode, wl, c, reqs, vl, sv, mp, 0, slot))
    if args.suite in ("provider", "all"):
        for wi, wl in enumerate(("nat10", "adv10", "sparse0p1", "unfiltered")):
            for ci, c in enumerate((1, 2, 4, 8, 16)):
                for r in range(1, args.reps + 1):
                    pair = [("pr7103", "b", MEM0_B), ("lazy", "c", MEM0_C)]
                    if (wi + ci + r) % 2 == 1:
                        pair.reverse()
                    for slot, (vl, sv, mp) in enumerate(pair):
                        jobs.append(("raw_provider", "provider", wl, c, args.provider_reqs, vl, sv, mp, r, slot))
    if args.suite in ("mem0-real", "all"):
        # Memory.search requires at least one of user_id/agent_id/run_id, so unfiltered is provider-only.
        for wi, wl in enumerate(("nat10", "adv10", "sparse0p1")):
            for ci, c in enumerate((1, 2, 4, 8, 16)):
                for r in range(1, args.reps + 1):
                    pair = [("pr7103", "b", MEM0_B), ("lazy", "c", MEM0_C)]
                    if (wi + ci + r) % 2 == 1:
                        pair.reverse()
                    for slot, (vl, sv, mp) in enumerate(pair):
                        jobs.append(("raw_mem0_real", "mem0-real", wl, c, args.mem0_reqs, vl, sv, mp, r, slot))

    t0 = time.monotonic()
    for i, (sub, mode, wl, c, reqs, vl, sv, mp, r, slot) in enumerate(jobs, 1):
        out_file = out_dir / sub / f"{mode}-{wl}-c{c}-{sv}-run{r}.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        if args.resume and (out_file.exists() or out_file.with_suffix(".json.gz").exists()):
            print(f"[{i}/{len(jobs)}] SKIP {out_file.name}", flush=True)
            continue
        res = run_one(args.python, mode, wl, c, reqs, vl, mp, r, slot, out_file)
        print(
            f"[{i}/{len(jobs)}] {res['config_id']}-{sv}-r{r} | rps={res['rps']:7.2f} "
            f"p50={res['p50_ms']:7.2f} p95={res['p95_ms']:7.2f} p99={res['p99_ms']:7.2f} "
            f"cpu={res['cpu_cores']:4.2f} rss={res['rss_mb']:6.1f}M gc2={res['gc2']:3d} "
            f"err={res['err']} of={res['of']} pf={res['pf']} iso={res['iso']} wall={res['wall_s']}s",
            flush=True,
        )

    wall = time.monotonic() - t0
    if args.suite != "pilot":
        man_path = out_dir / "environment_manifest.json"
        entries = []
        for sub in ("raw_provider", "raw_mem0_real"):
            d = out_dir / sub
            if d.exists():
                for fp in sorted(d.glob("*.json*")):
                    entries.append({"path": str(fp.relative_to(REPO_ROOT)), "bytes": fp.stat().st_size, "sha256": hashlib.sha256(fp.read_bytes()).hexdigest()})
        man = {
            "phase": "phase2c-concurrent-retrieval",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "base_phase2b_commit": subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip(),
            "branch": subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip(),
            "pinned_mem0_commit": subprocess.check_output(["git", "-C", str(MEM0_B), "rev-parse", "HEAD"], text=True).strip(),
            "source_b_sha256": hashlib.sha256((MEM0_B / "mem0/vector_stores/faiss.py").read_bytes()).hexdigest(),
            "source_c_sha256": hashlib.sha256((MEM0_C / "mem0/vector_stores/faiss.py").read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "threads": {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "torch_threads": 1},
            "design": {
                "concurrency_levels": [1, 2, 4, 8, 16],
                "workloads": ["nat10", "adv10", "sparse0p1", "unfiltered"],
                "modes": ["provider", "mem0-real"],
                "reps_per_config": args.reps,
                "provider_requests_per_process": args.provider_reqs,
                "mem0_real_requests_per_process": args.mem0_reqs,
                "model": "closed-loop ThreadPoolExecutor + Barrier(C) over immutable index",
            },
            "last_suite": args.suite,
            "last_suite_wall_s": round(wall, 2),
            "raw_files": entries,
        }
        man_path.write_text(json.dumps(man, indent=2) + "\n")
    print(f"DONE {args.suite} in {wall:.1f}s ({len(jobs)} jobs)", flush=True)


if __name__ == "__main__":
    main()
