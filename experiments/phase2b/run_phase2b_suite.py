"""Sequential, counterbalanced orchestrator for Phase 2B Stages A–D."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "experiments/phase2b/run_boundary.py"
OUT_DIR = REPO_ROOT / "results/phase2b"
MEM0_B = Path("/tmp/phase2a-mem0-b")
MEM0_C = Path("/tmp/phase2a-mem0-c")


def _cfg(
    config_id: str,
    stage: str,
    mode: str = "provider",
    size: int = 10000,
    eligibility_pct: float = 10.0,
    layout: str = "natural",
    filter_mode: str = "scope",
    top_k: int = 10,
    payload_mode: str = "default",
    payload_bytes: int = 0,
    payload_keys: int = 8,
    nested_bytes: int = 0,
) -> dict:
    return {
        "config_id": config_id,
        "stage": stage,
        "mode": mode,
        "size": size,
        "eligibility_pct": eligibility_pct,
        "layout": layout,
        "filter_mode": filter_mode,
        "top_k": top_k,
        "payload_mode": payload_mode,
        "payload_bytes": payload_bytes,
        "payload_keys": payload_keys,
        "nested_bytes": nested_bytes,
    }


def build_screening_configs() -> list[dict]:
    """29 non-duplicate provider configurations spanning Stages A, B, and C."""
    cfgs: list[dict] = []
    # Stage A: Filter selectivity (top_k=10, default payload, 10k)
    cfgs.append(_cfg("A_sel_0pct_k10", "A", eligibility_pct=0.0, layout="natural"))
    for pct in (0.1, 1.0, 10.0, 50.0):
        tag_pct = str(pct).replace(".", "p").rstrip("0").rstrip("p") if pct == int(pct) else str(pct).replace(".", "p")
        if pct == int(pct):
            tag_pct = str(int(pct))
        cfgs.append(_cfg(f"A_sel_{tag_pct}pct_nat_k10", "A", eligibility_pct=pct, layout="natural"))
        cfgs.append(_cfg(f"A_sel_{tag_pct}pct_adv_k10", "A", eligibility_pct=pct, layout="adversarial"))
    cfgs.append(_cfg("A_sel_100pct_filtered_k10", "A", eligibility_pct=100.0, layout="natural"))
    cfgs.append(_cfg("A_unfiltered_k10", "A", eligibility_pct=100.0, layout="natural", filter_mode="none"))

    # Stage B: Top-k sensitivity (1, 10, 50, 100 at 0.1%, 10%, 100%; skipping Stage A k=10 dupes)
    for pct, tag_pct in ((0.1, "0p1"), (10.0, "10"), (100.0, "100")):
        for k in (1, 50, 100):
            cfgs.append(_cfg(f"B_sel_{tag_pct}pct_nat_k{k}", "B", eligibility_pct=pct, layout="natural", top_k=k))
    # Insufficient-match + adversarial late ranking boundary
    cfgs.append(_cfg("B_sel_0p1pct_adv_k100", "B", eligibility_pct=0.1, layout="adversarial", top_k=100))

    # Stage C1: Uniform additional payload byte size (fixed 8 keys, 10% natural, top_k=10)
    for b in (0, 128, 1024, 4096):
        cfgs.append(
            _cfg(
                f"C_bytes_{b}_keys8",
                "C",
                eligibility_pct=10.0,
                layout="natural",
                top_k=10,
                payload_mode="uniform-bytes",
                payload_bytes=b,
                payload_keys=8,
            )
        )
    # Stage C2: Top-level key count & shallow-copy nesting structure (0 B blob)
    for keys, nbytes, label in ((4, 0, "C_keys_4_flat"), (16, 0, "C_keys_16_flat"), (64, 0, "C_keys_64_flat"), (64, 10240, "C_keys_64_nested10k")):
        cfgs.append(
            _cfg(
                label,
                "C",
                eligibility_pct=10.0,
                layout="natural",
                top_k=10,
                payload_mode="keys",
                payload_bytes=0,
                payload_keys=keys,
                nested_bytes=nbytes,
            )
        )
    return cfgs


def build_stage_d_configs() -> list[dict]:
    """6 representative boundary configs validated end-to-end via Memory.search (real MiniLM)."""
    return [
        _cfg("D_mem0_0pct_k10", "D", mode="mem0-real", eligibility_pct=0.0, layout="natural", top_k=10),
        _cfg("D_mem0_0p1pct_adv_k100", "D", mode="mem0-real", eligibility_pct=0.1, layout="adversarial", top_k=100),
        _cfg("D_mem0_10pct_nat_k10", "D", mode="mem0-real", eligibility_pct=10.0, layout="natural", top_k=10),
        _cfg("D_mem0_10pct_adv_k10", "D", mode="mem0-real", eligibility_pct=10.0, layout="adversarial", top_k=10),
        _cfg("D_mem0_100pct_filtered_k10", "D", mode="mem0-real", eligibility_pct=100.0, layout="natural", top_k=10),
        _cfg("D_mem0_100pct_filtered_k100", "D", mode="mem0-real", eligibility_pct=100.0, layout="natural", top_k=100),
    ]


def run_one(python_bin: str, cfg: dict, variant_label: str, mem0_path: Path, run_idx: int, slot: int, rounds: int, out_file: Path) -> dict:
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
        cfg["mode"],
        "--stage", cfg["stage"],
        "--config-id", cfg["config_id"],
        "--size", str(cfg["size"]),
        "--eligibility-pct", str(cfg["eligibility_pct"]),
        "--layout", cfg["layout"],
        "--filter-mode", cfg["filter_mode"],
        "--top-k", str(cfg["top_k"]),
        "--payload-mode", cfg["payload_mode"],
        "--payload-bytes", str(cfg["payload_bytes"]),
        "--payload-keys", str(cfg["payload_keys"]),
        "--nested-bytes", str(cfg["nested_bytes"]),
        "--run", str(run_idx),
        "--order-slot", str(slot),
        "--rounds", str(rounds),
        "--warmup-calls", "20",
        "--expected-variant", variant_label,
        "--output", str(out_file),
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    wall_s = round(time.monotonic() - t0, 3)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed {out_file.name} (rc={proc.returncode}):\n{proc.stderr}")
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    res["wall_s"] = wall_s
    return res


def update_manifest(python_bin: str, out_dir: Path, reps: int, rounds: int, suite: str, wall_s: float) -> None:
    man_path = out_dir / "environment_manifest.json"
    if man_path.exists():
        man = json.loads(man_path.read_text())
    else:
        pkg_code = (
            "import importlib.metadata as m, json\n"
            "pkgs = ['numpy','faiss-cpu','pydantic','qdrant-client','sentence-transformers','torch','openai','posthog','sqlalchemy','requests','matplotlib']\n"
            "print(json.dumps({p: (m.version(p) if p else None) for p in pkgs}))\n"
        )
        man = {
            "phase": "phase2b-performance-boundaries",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "base_phase2a_commit": subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip(),
            "branch": subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip(),
            "pinned_mem0_commit": subprocess.check_output(["git", "-C", str(MEM0_B), "rev-parse", "HEAD"], text=True).strip(),
            "source_b_sha256": hashlib.sha256((MEM0_B / "mem0/vector_stores/faiss.py").read_bytes()).hexdigest(),
            "source_c_sha256": hashlib.sha256((MEM0_C / "mem0/vector_stores/faiss.py").read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "threads": {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            "packages": json.loads(subprocess.check_output([python_bin, "-c", pkg_code], text=True)),
            "design": {
                "primary_repetitions": reps,
                "rounds_per_process": rounds,
                "timed_calls_per_process": rounds * 20,
                "timed_calls_per_variant_per_config": reps * rounds * 20,
                "warmup_calls_per_process": 20,
                "dataset_size": 10000,
                "reduction_note": (
                    "To cover 29 provider screening configs + 6 Memory.search boundary configs with 5 independent "
                    "paired counterbalanced processes within practical runtime, each process executed 10 shuffled "
                    "rounds (200 calls/process x 5 processes = 1,000 calls per variant per config)."
                ),
            },
            "raw_files": [],
        }
    entries = []
    for sub in ("raw_screening", "raw_stage_d"):
        d = out_dir / sub
        if not d.exists():
            continue
        for fp in sorted(d.glob("*.json*")):
            entries.append({"path": str(fp.relative_to(REPO_ROOT)), "bytes": fp.stat().st_size, "sha256": hashlib.sha256(fp.read_bytes()).hexdigest()})
    man["raw_files"] = entries
    man["last_suite"] = suite
    man["last_suite_wall_s"] = round(wall_s, 2)
    man["last_updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    man_path.write_text(json.dumps(man, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=("pilot", "screening", "stage-d", "all"))
    p.add_argument("--python", default="/tmp/phase2a-venv/bin/python")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    t0 = time.monotonic()
    jobs = []

    if args.suite == "pilot":
        pilot_cfgs = [
            _cfg("P_0pct_k10", "pilot", eligibility_pct=0.0, layout="natural", top_k=10),
            _cfg("P_0p1pct_adv_k100", "pilot", eligibility_pct=0.1, layout="adversarial", top_k=100),
            _cfg("P_100pct_k100", "pilot", eligibility_pct=100.0, layout="natural", top_k=100),
            _cfg("P_keys64_nested10k", "pilot", eligibility_pct=10.0, layout="natural", top_k=10, payload_mode="keys", payload_keys=64, nested_bytes=10240),
        ]
        for ci, cfg in enumerate(pilot_cfgs):
            for slot, (vl, sv, mp) in enumerate((("pr7103", "b", MEM0_B), ("lazy", "c", MEM0_C))):
                jobs.append(("pilot", cfg, vl, sv, mp, 0, slot, 5))
    if args.suite in ("screening", "all"):
        for ci, cfg in enumerate(build_screening_configs()):
            for r in range(1, args.reps + 1):
                pair = [("pr7103", "b", MEM0_B), ("lazy", "c", MEM0_C)]
                if (ci + r) % 2 == 1:
                    pair.reverse()
                for slot, (vl, sv, mp) in enumerate(pair):
                    jobs.append(("raw_screening", cfg, vl, sv, mp, r, slot, args.rounds))
    if args.suite in ("stage-d", "all"):
        for ci, cfg in enumerate(build_stage_d_configs()):
            for r in range(1, args.reps + 1):
                pair = [("pr7103", "b", MEM0_B), ("lazy", "c", MEM0_C)]
                if (ci + r) % 2 == 1:
                    pair.reverse()
                for slot, (vl, sv, mp) in enumerate(pair):
                    jobs.append(("raw_stage_d", cfg, vl, sv, mp, r, slot, args.rounds))

    for idx, (sub, cfg, vl, sv, mp, r, slot, rnds) in enumerate(jobs, 1):
        out_file = out_dir / sub / f"{cfg['config_id']}-{sv}-run{r}.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        if args.resume and (out_file.exists() or out_file.with_suffix(".json.gz").exists()):
            print(f"[{idx}/{len(jobs)}] SKIP {out_file.name}", flush=True)
            continue
        res = run_one(args.python, cfg, vl, mp, r, slot, rnds, out_file)
        print(
            f"[{idx}/{len(jobs)}] {cfg['config_id']}-{sv}-r{r} | p50={res['p50_ms']} p95={res['p95_ms']} "
            f"p99={res['p99_ms']} gc2={res['gc2']} ret=[{res['ret_min']},{res['ret_max']}] "
            f"err={res['err']} of={res['ofail']} pf={res['pfail']} wall={res['wall_s']}s",
            flush=True,
        )

    wall = time.monotonic() - t0
    if args.suite != "pilot":
        update_manifest(args.python, out_dir, args.reps, args.rounds, args.suite, wall)
    print(f"DONE {args.suite} in {wall:.1f}s ({len(jobs)} jobs)", flush=True)


if __name__ == "__main__":
    main()
