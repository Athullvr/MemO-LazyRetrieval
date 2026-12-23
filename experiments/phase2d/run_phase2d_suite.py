"""Sequential, counterbalanced orchestrator for Phase 2D open-loop benchmarks."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "experiments/phase2d/run_open_loop.py"
OUT_DIR = REPO_ROOT / "results/phase2d"
MEM0_B = Path("/tmp/phase2a-mem0-b")
MEM0_C = Path("/tmp/phase2a-mem0-c")


def run_one(
    py: str,
    mode: str,
    wl: str,
    pattern: str,
    workers: int,
    rate: float,
    duration_s: float,
    drain_s: float,
    deadline_s: float,
    qcap: int,
    vl: str,
    mpath: Path,
    run_idx: int,
    slot: int,
    out_file: Path,
) -> dict:
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "MEM0_TELEMETRY": "false",
            "HF_HUB_OFFLINE": "1",
            "MEM0_DIR": "/tmp/p2d-mem0-state",
            "PYTHONPATH": str(mpath),
        }
    )
    cmd = [
        py, str(RUNNER), mode,
        "--workload", wl,
        "--pattern", pattern,
        "--workers", str(workers),
        "--rate", str(rate),
        "--duration-s", str(duration_s),
        "--drain-s", str(drain_s),
        "--deadline-s", str(deadline_s),
        "--queue-capacity", str(qcap),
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


def build_jobs(suite: str, reps: int) -> list[tuple]:
    # (subdir, mode, wl, pattern, workers, rate, duration_s, drain_s, deadline_s, qcap, run_idx, slot, vl, sv, mpath)
    jobs: list[tuple] = []

    def add_pair(sub, mode, wl, pattern, workers, rate, dur, drain, dl, qcap, r, flip):
        pair = [("pr7103", "b", MEM0_B), ("lazy", "c", MEM0_C)]
        if flip:
            pair.reverse()
        for slot, (vl, sv, mp) in enumerate(pair):
            jobs.append((sub, mode, wl, pattern, workers, rate, dur, drain, dl, qcap, r, slot, vl, sv, mp))

    if suite == "pilot":
        for args in [
            ("provider", "nat10", "fixed", 16, 15, 2.0, 3.0, 1.0, 64),
            ("provider", "nat10", "fixed", 16, 100, 2.0, 3.0, 1.0, 64),
            ("provider", "nat10", "fixed", 16, 3000, 2.0, 3.0, 1.0, 64),
            ("provider", "nat10", "fixed", 16, 4500, 2.0, 3.0, 1.0, 64),
            ("mem0-real", "nat10", "fixed", 4, 10, 2.0, 3.0, 1.5, 32),
            ("mem0-real", "nat10", "fixed", 4, 150, 2.0, 3.0, 1.5, 32),
            ("mem0-real", "nat10", "fixed", 4, 240, 2.0, 3.0, 1.5, 32),
            ("provider", "unfiltered", "fixed", 16, 4000, 2.0, 3.0, 1.0, 64),
        ]:
            add_pair("pilot", *args, 0, False)
        return jobs

    provider_matrix = [
        # (wl, pattern, workers, rates, dur, drain, dl, qcap)
        ("nat10", "fixed", 16, [10, 20, 30, 100, 1000, 3000, 4000, 4500, 5500], 2.0, 2.5, 1.0, 64),
        ("nat10", "poisson", 16, [15, 25, 3000], 2.0, 2.5, 1.0, 64),
        ("adv10", "fixed", 4, [10, 20, 30, 100, 400, 800, 1100], 2.0, 2.5, 1.0, 32),
        ("sparse0p1", "fixed", 4, [10, 25, 150, 320], 2.0, 2.5, 1.0, 32),
        ("unfiltered", "fixed", 16, [1000, 4000, 7000], 1.5, 2.5, 1.0, 64),
    ]
    mem0_matrix = [
        ("nat10", "fixed", 4, [8, 15, 22, 60, 150, 200, 240, 300], 2.5, 3.0, 1.5, 32),
        ("nat10", "poisson", 4, [15, 60, 180], 2.5, 3.0, 1.5, 32),
        ("adv10", "fixed", 4, [8, 15, 22, 60, 120, 170, 220], 2.5, 3.0, 1.5, 32),
    ]

    if suite in ("provider", "all"):
        for wi, (wl, pat, w, rates, dur, drain, dl, qcap) in enumerate(provider_matrix):
            for ri, rate in enumerate(rates):
                for r in range(1, reps + 1):
                    add_pair("raw_provider", "provider", wl, pat, w, rate, dur, drain, dl, qcap, r, (wi + ri + r) % 2 == 1)
    if suite in ("mem0-real", "all"):
        for wi, (wl, pat, w, rates, dur, drain, dl, qcap) in enumerate(mem0_matrix):
            for ri, rate in enumerate(rates):
                for r in range(1, reps + 1):
                    add_pair("raw_mem0_real", "mem0-real", wl, pat, w, rate, dur, drain, dl, qcap, r, (wi + ri + r) % 2 == 1)
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=("pilot", "provider", "mem0-real", "all"))
    p.add_argument("--python", default="/tmp/phase2a-venv/bin/python")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--compress", action="store_true", help="Compress each completed JSON to deterministic gzip-9")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    jobs = build_jobs(args.suite, args.reps)
    t0 = time.monotonic()

    for i, (sub, mode, wl, pat, w, rate, dur, drain, dl, qcap, r, slot, vl, sv, mp) in enumerate(jobs, 1):
        out_file = out_dir / sub / f"{mode}-{wl}-{pat}-w{w}-r{int(round(rate))}-{sv}-run{r}.json"
        gz_file = out_file.with_suffix(".json.gz")
        out_file.parent.mkdir(parents=True, exist_ok=True)
        if args.resume and (out_file.exists() or gz_file.exists()):
            print(f"[{i}/{len(jobs)}] SKIP {out_file.name}", flush=True)
            continue
        res = run_one(args.python, mode, wl, pat, w, rate, dur, drain, dl, qcap, vl, mp, r, slot, out_file)
        if args.compress:
            raw_bytes = out_file.read_bytes()
            with gz_file.open("wb") as fh:
                with gzip.GzipFile(filename="", mode="wb", fileobj=fh, compresslevel=9, mtime=0) as gz:
                    gz.write(raw_bytes)
            out_file.unlink()
        print(
            f"[{i}/{len(jobs)}] {res['config_id']}-{sv}-r{r} | off={res['off']:5d} ok={res['ok']:5d} "
            f"rej={res['rej']:4d} to={res['to_q'] + res['to_e']:4d} unf={res['unf']:2d} "
            f"ok_rps={res['ok_rps']:6.1f} gd99={res['gd_p99']:4.2f} q95={res['q_p95']:6.1f} "
            f"r95={res['resp_p95']:6.1f} r99={res['resp_p99']:6.1f} qm={res['qmax']:2d} qe={res['qend']:2d} "
            f"cpu={res['core']:4.2f} gc2={res['gc2']:3d} "
            f"err={res['err']} of={res['of']} pf={res['pf']} iso={res['iso']} wall={res['wall_s']}s",
            flush=True,
        )

    wall = time.monotonic() - t0
    print(f"DONE {args.suite} in {wall:.1f}s ({len(jobs)} jobs)", flush=True)


if __name__ == "__main__":
    main()
