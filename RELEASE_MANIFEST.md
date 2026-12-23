# Release manifest

This manifest documents the consolidated **MemO-LazyRetrieval** research repository covering **Phases 1C-G v2, 2A, 2B, 2C, and 2D** (all planned Mem0 experimental phases). The original Phase 1 release commit (`bebbcb3`) and all phase research branches remain preserved intact.

## Included

- **Top-level & governance:** `README.md`, `CITATION.cff`, `LICENSE` (Apache-2.0, preserving upstream Mem0 `Copyright [2023] [Taranjeet Singh]` notice), `.gitignore`, `RELEASE_MANIFEST.md`, `PUBLICATION_READINESS.md`.
- **Canonical record & docs:**
  - `docs/CONSOLIDATED_RESEARCH_RESULTS.md` (authoritative cross-phase record)
  - `docs/consolidated_scientific_review.md` (critical review across Phases 1–2B)
  - `docs/phase2a_tail_latency_report.md`, `docs/phase2b_performance_boundaries_report.md`, `docs/phase2c_concurrent_retrieval_report.md`, `docs/phase2d_queueing_saturation_report.md`
  - `docs/METHODOLOGY.md`, `docs/REPRODUCIBILITY.md`, `docs/LIMITATIONS.md`, `docs/UPSTREAM_CONTRIBUTION.md`, `docs/THIRD_PARTY_NOTICES.md`, `docs/technical-report/README.md`
- **Monochrome scientific figures (21 PNGs):** `docs/figures/{phase2a,phase2b,phase2c,phase2d}/`
- **Experiments & frozen optimization:**
  - `experiments/phase1c/` (`pr7103-provider.patch`, `1cf-lazy-materialization.patch` SHA-256 `aea9ddaf...`, tests, scripts, fixtures, `mem0-environment-freeze.txt`)
  - `experiments/phase2a/`, `experiments/phase2b/`, `experiments/phase2c/`, `experiments/phase2d/` (runners, orchestrators, analyzers, figure scripts)
- **Raw measurements, summaries & integrity manifests (verified OK):**
  - `results/phase1c/`: `84/84` raw run JSONs + `1cg2-summary.json` match `1cg2-environment.json`
  - `results/phase2a/`: `124/124` lossless `.json.gz` (`50.37 MB → 2.74 MB`), dual SHA-256 verified
  - `results/phase2b/`: `350/350` lossless `.json.gz` (`2.08 MB → 0.78 MB`), dual SHA-256 verified
  - `results/phase2c/`: `350/350` lossless `.json.gz` (`1.22 MB → 0.55 MB`) + 12 async compatibility logs, dual SHA-256 verified
  - `results/phase2d/`: `440/440` lossless `.json.gz` (`44.30 MB → 9.94 MB`), dual SHA-256 verified

## External Dependencies (Not Bundled)

Reproduction requires obtaining externally:
- Pinned upstream Mem0 source checkout at commit `01e71093f862b7a76d83384433f7be3a955da06e` (Apache-2.0).
- Local generated synthetic corpus (`memory-records.jsonl`, SHA-256 `4fcb6611...`) and embeddings (`embeddings-10000.npz`, SHA-256 `ea5fbda3...`).
- Hugging Face `sentence-transformers/all-MiniLM-L6-v2` rev `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (Apache-2.0, cached locally for offline runs).

## Excluded (Preserved Locally Outside This Repository)

- All Moss-specific code, SDK/runtime, configs, lockfiles, service data, measurements, and cross-system comparisons (kept strictly separate and private).
- Original pre-migration working repository history, `.env`, `.markdown-collab/`, and ignored artifacts (stored in local private archive, never uploaded).
- Forthcoming technical report PDF (`docs/technical-report.pdf`, not yet built).
