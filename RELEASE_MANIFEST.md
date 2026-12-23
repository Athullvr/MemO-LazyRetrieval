# Release manifest

This is the proposed clean Mem0-only release tree. The original repository and its full history remain in a separate private local backup. Inclusion in this draft is not a rights clearance.

## Included

- `README.md`, `CITATION.cff`, `.gitignore`, this manifest and `PUBLICATION_READINESS.md`.
- `LICENSE.proposed`: complete Apache-2.0 text for review. Its application to eligible original code requires the author's approval and ownership confirmation; it does not relicense third-party content.
- `docs/METHODOLOGY.md`, `docs/REPRODUCIBILITY.md`, `docs/LIMITATIONS.md`, `docs/UPSTREAM_CONTRIBUTION.md`, `docs/THIRD_PARTY_NOTICES.md` and `docs/technical-report/README.md`.
- `experiments/phase1c/pr7103-provider.patch`, `1cf-lazy-materialization.patch`, `1ch2-behavior-test.patch`, `1ch2_behavior_tests.py`, `1cf_correctness.py`, `1cf_focused_tests.py`, `1cg_realistic.py`, `1cg_allocations.py`, `1cg_summarize.py`, `mem0-environment-freeze.txt`, and `fixtures/filtered-v1.json`.
- Preserved `results/phase1c/1cg*` and `1cf*` files: timing and diagnostic measurements, correctness results, original provenance, v2 environment manifest and summary. Run-file hashes are documented in the v2 manifest.

## Excluded

- All earlier Moss-specific code, SDK/runtime, configurations, lockfiles, service data, experiments, measurements, original reports and cross-system comparisons. No proprietary SDK binaries, credentials, local virtual environment or model weights are included.
- Earlier research history, worktree-only files and ignored artifacts are in the private backup, not the public history.
- Generated corpus, cached embedding NPZ and model snapshots are not distributed. The former two were backed up privately and their hashes verified; see [reproduction](docs/REPRODUCIBILITY.md).
- The full upstream Mem0 checkout, full PR test update, original final 40/40 console output and forthcoming technical report PDF are not included.

The unmodified Mem0 v2 environment manifest records a `moss_cloud_calls` field with value zero as part of experiment provenance. It contains no Moss service data or measurements. It is retained byte-for-byte so its provenance is not silently altered; the author must approve retaining this incidental historical metadata. No other case-insensitive `moss` text was found in the proposed public tree before these publication notes were added.
