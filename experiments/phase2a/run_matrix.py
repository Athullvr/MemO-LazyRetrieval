"""Sequential, counterbalanced orchestrator for Phase 2A tail-latency experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "experiments/phase2a/run_tail_latency.py"
DEFAULT_OUT_DIR = REPO_ROOT / "results/phase2a"
MEM0_B = Path("/tmp/phase2a-mem0-b")
MEM0_C = Path("/tmp/phase2a-mem0-c")


def run_one(
    python_bin: str,
    mem0_path: Path,
    variant_label: str,
    mode: str,
    size: int,
    layout: str,
    filter_mode: str,
    run_idx: int,
    order_slot: int,
    rounds: int,
    warmup_calls: int,
    gc_mode: str,
    track_gc: bool,
    phase_label: str,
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
            "MEM0_DIR": "/tmp/phase2a-mem0-state",
            "PYTHONPATH": str(mem0_path),
        }
    )
    cmd = [
        python_bin,
        str(RUNNER),
        mode,
        "--size",
        str(size),
        "--layout",
        layout,
        "--filter-mode",
        filter_mode,
        "--top-k",
        "10",
        "--run",
        str(run_idx),
        "--order-slot",
        str(order_slot),
        "--rounds",
        str(rounds),
        "--warmup-calls",
        str(warmup_calls),
        "--gc-mode",
        gc_mode,
        "--expected-variant",
        variant_label,
        "--phase-label",
        phase_label,
        "--output",
        str(out_file),
    ]
    if track_gc:
        cmd.append("--track-gc")
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    wall_s = round(time.monotonic() - t0, 3)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Run failed ({out_file.name}, rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    summary["wall_s"] = wall_s
    return summary


def build_primary_jobs(reps: int, rounds: int) -> list[dict]:
    """20 configs x reps independent processes, counterbalanced B/C order."""
    configs = [
        # Filtered primary configurations
        ("provider", 1000, "natural", "scope"),
        ("provider", 1000, "adversarial", "scope"),
        ("provider", 10000, "natural", "scope"),
        ("provider", 10000, "adversarial", "scope"),
        ("mem0-real", 1000, "natural", "scope"),
        ("mem0-real", 1000, "adversarial", "scope"),
        ("mem0-real", 10000, "natural", "scope"),
        ("mem0-real", 10000, "adversarial", "scope"),
        # Unfiltered negative controls
        ("provider", 1000, "natural", "none"),
        ("provider", 10000, "natural", "none"),
    ]
    jobs = []
    for cfg_idx, (mode, size, layout, filter_mode) in enumerate(configs):
        for run_idx in range(1, reps + 1):
            # Counterbalance B/C order across both configuration index and repetition
            b_first = ((cfg_idx + run_idx) % 2) == 0
            pair = [("pr7103", "b", MEM0_B), ("lazy", "c", MEM0_C)]
            if not b_first:
                pair.reverse()
            for slot, (variant_label, short_v, mpath) in enumerate(pair):
                tag = f"{mode}-{size}-{layout}-{filter_mode}-{short_v}-run{run_idx}"
                jobs.append(
                    {
                        "tag": tag,
                        "mode": mode,
                        "size": size,
                        "layout": layout,
                        "filter_mode": filter_mode,
                        "variant_label": variant_label,
                        "short_v": short_v,
                        "mem0_path": mpath,
                        "run_idx": run_idx,
                        "order_slot": slot,
                        "rounds": rounds,
                        "gc_mode": "default",
                        "track_gc": False,
                        "phase_label": "phase2a-primary-v1",
                    }
                )
    return jobs


def build_diagnostic_jobs() -> list[dict]:
    """Separate GC-callback & GC-disabled diagnostic runs (never mixed into primary)."""
    jobs = []
    diag_configs = [
        ("provider", 10000, "natural", "scope"),
        ("provider", 10000, "adversarial", "scope"),
        ("mem0-real", 10000, "natural", "scope"),
    ]
    for cfg_idx, (mode, size, layout, filter_mode) in enumerate(diag_configs):
        for gc_mode, track_gc in (("default", True), ("disabled", False)):
            for run_idx in (1, 2):
                b_first = ((cfg_idx + run_idx) % 2) == 0
                pair = [("pr7103", "b", MEM0_B), ("lazy", "c", MEM0_C)]
                if not b_first:
                    pair.reverse()
                for slot, (variant_label, short_v, mpath) in enumerate(pair):
                    tag = f"diag-{mode}-{size}-{layout}-{filter_mode}-gc_{gc_mode}-{short_v}-run{run_idx}"
                    jobs.append(
                        {
                            "tag": tag,
                            "mode": mode,
                            "size": size,
                            "layout": layout,
                            "filter_mode": filter_mode,
                            "variant_label": variant_label,
                            "short_v": short_v,
                            "mem0_path": mpath,
                            "run_idx": run_idx,
                            "order_slot": slot,
                            "rounds": 15,  # 300 timed calls per diagnostic run
                            "gc_mode": gc_mode,
                            "track_gc": track_gc,
                            "phase_label": f"phase2a-diag-gc-{gc_mode}",
                        }
                    )
    return jobs


def collect_env_manifest(python_bin: str, out_dir: Path, reps: int, rounds: int) -> dict:
    pkg_code = (
        "import importlib.metadata as m, json\n"
        "pkgs = ['numpy','faiss-cpu','pydantic','qdrant-client','sentence-transformers','torch','openai','posthog','sqlalchemy','requests','matplotlib']\n"
        "out = {}\n"
        "for p in pkgs:\n"
        "  try: out[p] = m.version(p)\n"
        "  except Exception: out[p] = None\n"
        "print(json.dumps(out))\n"
    )
    pkgs = json.loads(subprocess.check_output([python_bin, "-c", pkg_code], text=True))
    mem0_commit = subprocess.check_output(["git", "-C", str(MEM0_B), "rev-parse", "HEAD"], text=True).strip()
    src_b_sha = hashlib.sha256((MEM0_B / "mem0/vector_stores/faiss.py").read_bytes()).hexdigest()
    src_c_sha = hashlib.sha256((MEM0_C / "mem0/vector_stores/faiss.py").read_bytes()).hexdigest()
    cpu_model = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem_total = ""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_total = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass

    return {
        "phase": "phase2a-tail-latency",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_release_commit": subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "branch": subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True
        ).strip(),
        "pinned_mem0_commit": mem0_commit,
        "source_b_sha256": src_b_sha,
        "source_c_sha256": src_c_sha,
        "runner_sha256": hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
        "python": sys.version,
        "benchmark_python_version": subprocess.check_output(
            [python_bin, "-c", "import sys; print(sys.version)"], text=True
        ).strip(),
        "platform": platform.platform(),
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "mem_total": mem_total,
        "packages": pkgs,
        "threads": {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        "design": {
            "primary_repetitions": reps,
            "primary_rounds_per_process": rounds,
            "timed_calls_per_process": rounds * 20,
            "warmup_calls_per_process": 20,
            "top_k": 10,
            "eligibility_percent": 10,
            "counterbalancing": "B/C order alternated by (config_index + run_index) mod 2",
            "gc_mode_primary": "default (gc.collect() once before warm-up, normal automatic GC during measurement)",
            "diagnostics_gc_modes": ["default with gc.callbacks", "disabled during timed window"],
        },
        "raw_files": [],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=("primary", "diagnostics", "all"))
    parser.add_argument("--python", default="/tmp/phase2a-venv/bin/python")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"
    diag_dir = out_dir / "diagnostics"
    raw_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "environment_manifest.json"
    if not manifest_path.exists():
        manifest = collect_env_manifest(args.python, out_dir, args.reps, args.rounds)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        manifest = json.loads(manifest_path.read_text())

    jobs = []
    if args.suite in ("primary", "all"):
        jobs.extend(("raw", j) for j in build_primary_jobs(args.reps, args.rounds))
    if args.suite in ("diagnostics", "all"):
        jobs.extend(("diag", j) for j in build_diagnostic_jobs())

    t_suite0 = time.monotonic()
    for idx, (kind, job) in enumerate(jobs, 1):
        target_dir = raw_dir if kind == "raw" else diag_dir
        out_file = target_dir / f"{job['tag']}.json"
        if args.resume and out_file.exists():
            print(f"[{idx}/{len(jobs)}] SKIP {out_file.name}", flush=True)
            continue
        summary = run_one(
            python_bin=args.python,
            mem0_path=job["mem0_path"],
            variant_label=job["variant_label"],
            mode=job["mode"],
            size=job["size"],
            layout=job["layout"],
            filter_mode=job["filter_mode"],
            run_idx=job["run_idx"],
            order_slot=job["order_slot"],
            rounds=job["rounds"],
            warmup_calls=20,
            gc_mode=job["gc_mode"],
            track_gc=job["track_gc"],
            phase_label=job["phase_label"],
            out_file=out_file,
        )
        print(
            f"[{idx}/{len(jobs)}] {job['tag']} | p50={summary['p50_ms']} p95={summary['p95_ms']} "
            f"p99={summary['p99_ms']} max={summary['max_ms']} gc0={summary['gc_gen0_delta']} "
            f"gc2={summary['gc_gen2_delta']} err={summary['errors']} wall={summary['wall_s']}s",
            flush=True,
        )

    # Refresh manifest raw file SHA-256 index
    file_entries = []
    for folder in (raw_dir, diag_dir):
        for p in sorted(folder.glob("*.json")):
            file_entries.append(
                {
                    "path": str(p.relative_to(REPO_ROOT)),
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                    "bytes": p.stat().st_size,
                }
            )
    manifest["raw_files"] = file_entries
    manifest["last_updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["last_suite"] = args.suite
    manifest["last_suite_wall_s"] = round(time.monotonic() - t_suite0, 2)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"DONE {args.suite} in {manifest['last_suite_wall_s']}s ({len(file_entries)} files indexed)", flush=True)


if __name__ == "__main__":
    main()
