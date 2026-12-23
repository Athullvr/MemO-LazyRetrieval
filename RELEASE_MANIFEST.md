# Release manifest

This manifest documents the 231-file clean Mem0-only release repository (219 experiment, fixture, patch, and result files plus 12 root and documentation files). The original repository and its full history remain in a separate private local archive.

## Included

- `README.md`, `CITATION.cff`, `.gitignore`, this manifest and `PUBLICATION_READINESS.md`.
- `LICENSE`: Apache-2.0 text (preserving Mem0's upstream `Copyright [2023] [Taranjeet Singh]` notice). Original project materials owned and authorized by Athul V.R. are licensed under Apache-2.0; third-party materials remain governed by their own terms.
- `docs/METHODOLOGY.md`, `docs/REPRODUCIBILITY.md`, `docs/LIMITATIONS.md`, `docs/UPSTREAM_CONTRIBUTION.md`, `docs/THIRD_PARTY_NOTICES.md` and `docs/technical-report/README.md`.
- `experiments/phase1c/pr7103-provider.patch`, `1cf-lazy-materialization.patch`, `1ch2-behavior-test.patch`, `1ch2_behavior_tests.py`, `1cf_correctness.py`, `1cf_focused_tests.py`, `1cg_realistic.py`, `1cg_allocations.py`, `1cg_summarize.py`, `mem0-environment-freeze.txt`, and `fixtures/filtered-v1.json`.
- Preserved `results/phase1c/1cg*` and `1cf*` files: timing and diagnostic measurements, correctness results, original provenance, v2 environment manifest and summary. All 84 raw run hashes, the summary hash, and experiment code hashes match `results/phase1c/1cg2-environment.json`.

## Excluded (preserved locally outside this repository)

- All earlier Moss-specific code, SDK/runtime, configurations, lockfiles, service data, experiments, measurements, original reports and cross-system comparisons (redistribution terms unresolved; kept private).
- Earlier research history, worktree-only files, `.env`, `.markdown-collab/`, and ignored artifacts (stored in `publication-work/private-backup/original-repository.tar`, never uploaded).
- Generated corpus JSONL, cached embedding NPZ, and model snapshots (stored locally or obtained separately from Hugging Face under Apache-2.0).
- The full upstream Mem0 checkout, full PR test update patch, original final 40/40 console output (not preserved at capture time), and forthcoming technical report PDF.

The unmodified Mem0 v2 environment manifest (`results/phase1c/1cg2-environment.json`) records `constraints_observed` with zero-valued provenance counters (`moss_cloud_calls: 0`, `paid_api_calls: 0`, `credit_consumption: 0`, `celestin_changes: 0`, `upstream_comments_or_prs: 0`). It contains no Moss service data, code, or measurements and is retained byte-for-byte to preserve raw provenance integrity.
