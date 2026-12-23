# Reproducibility

These instructions describe the historical experiment; they have not been validated as a turnkey setup. Do not overwrite the preserved results. The complete historical benchmark environment is not captured by a portable lockfile.

## Source and environment

Use Mem0 commit `01e71093f862b7a76d83384433f7be3a955da06e` in two separate source copies. Apply [the baseline provider patch](../experiments/phase1c/pr7103-provider.patch) to both, then [the lazy patch](../experiments/phase1c/1cf-lazy-materialization.patch) to C only. These reconstruct the PR #7103 provider change on the pinned source; neither copy is the exact PR head. Check patch applicability and source hashes before proceeding:

```sh
# MEM0_B and MEM0_C are separate clean copies already at the pinned revision.
RESEARCH_ROOT="$PWD"
git -C "$MEM0_B" rev-parse HEAD
git -C "$MEM0_B" apply --check "$RESEARCH_ROOT/experiments/phase1c/pr7103-provider.patch"
git -C "$MEM0_B" apply "$RESEARCH_ROOT/experiments/phase1c/pr7103-provider.patch"
git -C "$MEM0_C" apply "$RESEARCH_ROOT/experiments/phase1c/pr7103-provider.patch"
git -C "$MEM0_C" apply --check "$RESEARCH_ROOT/experiments/phase1c/1cf-lazy-materialization.patch"
git -C "$MEM0_C" apply "$RESEARCH_ROOT/experiments/phase1c/1cf-lazy-materialization.patch"
sha256sum "$MEM0_B/mem0/vector_stores/faiss.py" "$MEM0_C/mem0/vector_stores/faiss.py"
```

Expected B SHA-256: `5fd5b5190c8f94b2403d8841b58ed97b3893d8ba6754ccd14f28855a7efab7d5`; C: `fad20340301a1c3c55e9919ae6a6afe2ddacb94180650ab2bc85aef19350007e`. The base provider is `d3ea8cf2240bd9d3c4a8a33b222350297e2dc11bffc3ddddf80d6b06df5e159d`.

The [manifest](../results/phase1c/1cg2-environment.json) records Python 3.12.16, Mem0 2.2.1, NumPy 2.5.5, FAISS CPU 1.16.1, Pydantic 2.14.4, Qdrant client 1.20.1, Sentence Transformers 5.7.0 and PyTorch 2.16.0. It records Intel Core i5-13450HX, Linux x86-64, CPU only, 16 logical CPUs, 15 GiB visible, and `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`. The capture involved multiple environments; the included freeze is not a complete resolved benchmark environment. Prepare an interpreter with the recorded versions and dependencies separately and verify imports and version availability.

The model is `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; recorded weights SHA-256 is `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`. The script expects the model snapshot in the Hugging Face cache under the current home directory. Obtain and verify it separately subject to its terms; no model download is part of these instructions.

## Dataset and run commands

The original JSONL and NPZ are ephemeral files under `/tmp/memorybench-1cg`. Their recorded SHA-256 values are `4fcb661155d80630bf7abd82a59abb33805a928068ed80d852e85d866a9e59ac` and `ea5fbda3259e32186f8b41733f97e92aba7bb895653fef0c67ed4c51d6684d93`. Their manifest hash is `fb22cb6a751ecf04132b669a5cc733fa40042b1a21f44598d2444fc9263fc8d1`. They may still exist on the original host but are not committed. Preparation refuses to run if either temporary file **or** `results/phase1c/1cg-provenance.json` exists; it writes that manifest relative to the working directory. To regenerate, use an isolated scratch working directory with an empty `results/phase1c/`, and ensure `/tmp/memorybench-1cg` does not contain data you need. Do not remove original evidence. The fixed temporary path may require a different isolated machine/container or a reviewed portability change. The command shape, from that scratch directory, is:

```sh
mkdir -p results/phase1c
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  HF_HUB_OFFLINE=1 "$BENCH_PYTHON" "$RESEARCH_ROOT/experiments/phase1c/1cg_realistic.py" prepare
```

Preparation can be expensive and produces new artifacts; the NPZ and generated manifest may not be bitwise identical even with matching inputs. Compare hashes and record differences. The profiling command expects both `/tmp/memorybench-1cg` artifacts and the original relative `results/phase1c/1cg-provenance.json`; run from the research root after preparing data and check its hash. This example uses B and an unused output path:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MEM0_TELEMETRY=false HF_HUB_OFFLINE=1 MEM0_DIR=/tmp/memorybench-mem0-validation
PYTHONPATH="$MEM0_B" "$BENCH_PYTHON" experiments/phase1c/1cg_realistic.py provider \
  --size 10000 --layout natural --run 1 --rounds 5 --output /tmp/new-1cg-provider-b.json
```

Repeat with `MEM0_C`, all three runs, sizes 1000/10000, layouts natural/adversarial, and modes `provider`, `mem0-cached`, and `mem0-real`; add `--filter-mode none` for the provider control. Use fresh output names. Correctness checks occur in the harness after timing. Do not write into preserved result paths; `1cg_summarize.py` defaults to the tracked summary, so use a scratch copy and an explicit scratch `--output` when aggregating.

Additional differential and regression command shapes, from the repository root, are:

```sh
PYTHONPATH="$MEM0_B" MEM0_TELEMETRY=false MEM0_DIR=/tmp/mem0-check \
  "$BENCH_PYTHON" experiments/phase1c/1cf_correctness.py --output /tmp/new-correctness-b.json
LAZYRECALL_VARIANT=baseline PYTHONPATH="$MEM0_B" MEM0_TELEMETRY=false MEM0_DIR=/tmp/mem0-check \
  "$QA_PYTHON" -m pytest "$MEM0_B/tests/vector_stores/test_faiss.py" experiments/phase1c/1ch2_behavior_tests.py -q
```

Repeat with `MEM0_C`, `LAZYRECALL_VARIANT=lazy`, and a fresh correctness output. The 40-test configuration requires the PR's upstream test update, then the [behavior replacement](../experiments/phase1c/1ch2-behavior-test.patch), in both source copies; the PR test update is not separately preserved as a standalone patch here. Reconstruct and review it from the exact upstream PR before applying the behavior replacement. Pytest 9.2.0, pytest-asyncio 1.5.0 and pytest-mock were reported; the final 40/40 console output was not preserved. Earlier 39/39 reports and unresolved timeouts are summarized in [upstream status](UPSTREAM_CONTRIBUTION.md).

## Evidence integrity

The manifest lists 84 raw run files and their SHA-256 hashes, plus the summary and experiment-time code hashes. All 84 and the summary matched during the final publication audit; the current three harnesses and lazy patch also match their recorded hashes. Raw manifests retain generic `/tmp/memorybench-*` paths and hardware/platform metadata (`Linux-7.2.15-4-omarchy-x86_64-with-glibc2.44`, `13th Gen Intel(R) Core(TM) i5-13450HX`) with no usernames, emails, hostnames, or credentials. The repository does not contain the original full console logs, exact generated model environment lock, or a demonstrated portable end-to-end reproduction. Do not infer bitwise reproducibility from matching source hashes.
