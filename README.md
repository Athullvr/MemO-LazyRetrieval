# MemO-LazyRetrieval

**Lazy Result Materialization for Filtered FAISS Retrieval in Mem0** — an independent ML systems research study characterizing sequential latency, allocation/GC overhead, performance boundaries, closed-loop concurrency, and open-loop queueing/saturation on controlled CPU workloads.

> Not an official Mem0 project or a claim of production-wide performance. Credit for the underlying full-index recall correction belongs to [PR #7103](https://github.com/mem0ai/mem0/pull/7103) (xu-jia-ming) and [PR #7067](https://github.com/mem0ai/mem0/pull/7067) (rajatnagda45). No upstream acceptance or merge is implied.

---

## Executive Summary & Key Verified Findings

Across **5 completed experimental phases** (`138` configuration pairs, **`663,913` executed primary calls**, **`932,392` offered/requested primary calls**, **`8,760` diagnostic/probe queries**, **`0` correctness violations**), lazy result materialization (**Variant C**) preserves exact filtered retrieval semantics against the **reconstructed PR #7103 full-index baseline (Baseline B)** while eliminating wasted Python object allocation and cyclic GC stalls:

| Finding | Measured Result | Exact Scope & Boundary |
|---|---|---|
| Sequential P50 latency | **`16.29×`** (`25.586 → 1.571 ms`) | Phase 1C-G v2, `provider` 10k natural, 10% eligible, `top_k=10` (pooled median ratio) |
| Traced Python peak allocation | **`−98.36%`** (`7.88 MB → 0.13 MB`) | `tracemalloc` peak above start; `OutputData` + shallow `dict.copy()`: `10,000 → 10` |
| Max boundary P50 speedup | **`32.52×`** `[30.68×, 34.47×]` | Phase 2B paired geo-mean (`N=5`), `provider` 10k, 64 keys + 10 KB nested |
| End-to-end `Memory.search` P50 | **`3.20×–3.40×`** (P99: `13.67×–16.99×`) | Phases 1C-G v2 / 2A / 2B, 10k natural, local CPU `all-MiniLM-L6-v2` |
| Closed-loop concurrent RPS | **`159.99×`** provider (`C=16`) / **`11.94×`** `Memory.search` (`C=4`) | Phase 2C paired geo-mean (`N=5`), 10k natural (`20.7 → 3,309.4` / `17.0 → 203.0 req/s`) |
| Open-loop sustainable capacity | **`150.0×`** provider (`W=16`) / **`13.3×`** `Memory.search` (`W=4`) | Phase 2D max tested rate passing all 6 median criteria (`20 → 3,000` / `15 → 200 req/s`) |

All numbers derive from retained summaries indexed in [docs/CONSOLIDATED_RESEARCH_RESULTS.md](docs/CONSOLIDATED_RESEARCH_RESULTS.md).

---

## The Original Performance Problem

In Mem0 [issue #6998](https://github.com/mem0ai/mem0/issues/6998), fetching only `2 * top_k` nearest neighbors before applying metadata filters caused recall loss. [PR #7103](https://github.com/mem0ai/mem0/pull/7103) proposed searching the full index (`fetch_k = ntotal`). However, reconstructing that correction on pinned Mem0 (`01e71093...`) eagerly allocates an `OutputData` Pydantic object and performs a **shallow** `payload.copy()` for *all* `ntotal` candidates before filtering — discarding 9,990 of 10,000 constructed outputs for `top_k = 10`.

## Lazy Materialization Architecture

```mermaid
flowchart LR
  subgraph B["Baseline B (reconstructed PR #7103)"]
    B1[Full-index FAISS search] --> B2["Copy + construct all ntotal outputs"]
    B2 --> B3["Apply filter & take top_k"]
  end
  subgraph C["Variant C (lazy materialization)"]
    C1[Full-index FAISS search] --> C2[Inspect ranked docstore metadata]
    C2 --> C3["Copy + construct accepted only"]
    C3 --> C4[Stop at top_k accepted]
  end
```

Frozen patch: [experiments/phase1c/1cf-lazy-materialization.patch](experiments/phase1c/1cf-lazy-materialization.patch) (SHA-256 `aea9ddaf...`, untouched across Phases 1–2D).

---

## Consolidated Experimental Results

| Phase | Regime | Config Pairs | Offered | Executed | Diag / Probes | Correctness Fails |
|---|---|---:|---:|---:|---:|---:|
| Phase 1C-G v2 | Sequential validation (`1k, 10k`) | 14 | 8,400 | 8,400 | — | 0 |
| Phase 2A | Tail latency & GC diagnosis | 10 | 100,000 | 100,000 | 7,600 | 0 |
| Phase 2B | Performance boundaries | 35 | 70,000 | 70,000 | 1,160 | 0 |
| Phase 2C | Closed-loop concurrent (`C=1–16`) | 35 | 44,000 | 44,000 | — | 0 |
| Phase 2D | Open-loop queueing & saturation | 44 | 709,992 | 441,513* | — | 0 |
| **Total** | **Non-double-counted primary** | **138** | **932,392** | **663,913** | **8,760** | **0** |

*\*Phase 2D: `436,787` `completed_ok` + `4,726` `timeout_exec` executed; `263,808` `rejected` + `4,671` `timeout_queue`; `0` errors, `0` unfinished.*

---

## Sequential Latency, Allocation & GC Tail Latency

Eager materialization pushes CPython's container counter past cyclic GC thresholds (`[700, 10, 10]`), triggering `222–421` Gen-2 collections per 1,000 10k calls (vs. **`0`** in Variant C) with `collected = 0`. Disabling GC solely for diagnosis dropped Baseline B's `Memory.search` 10k natural P99 from `210.2–212.1 ms → 36.1–44.6 ms` while Variant C barely shifted (`12.94–13.20 → 12.69–14.70 ms`).

![Phase 2A: P50, P95, and P99 Tail Latency Comparison](docs/figures/phase2a/fig1_percentile_comparison.png)

![Phase 2A: Diagnostic GC Pause Overlay](docs/figures/phase2a/fig5_gc_diagnostics.png)

---

## Performance Boundaries

Across **`0% → 100%` nonempty filter selectivity**, **`top_k = 1 → 100`**, and **`0 B → 4,096 B` / `4 → 64` top-level keys**, **no filtered crossover point was observed**:
- `provider` P50 paired speedups spanned **`4.64×`** (`0.1%` adv) and **`4.93×`** (`0%` empty match) to **`18.80×`** (`50%` natural) and **`32.52×`** (`64` keys + 10 KB nested).
- Shallow `dict.copy()` semantics kept `tracemalloc` peak flat across blob bytes (`7.89 MB`), while scaling `3×` from `4 → 64` keys (`7.01 → 21.01 MB`).
- Variant C's remaining filtered latency correlated linearly with predicate scan depth (`r = 0.991`).

![Phase 2B: Filter Selectivity Sweep](docs/figures/phase2b/fig1_selectivity_sweep.png)

---

## Concurrent Retrieval & Scalability

Under closed-loop concurrency (`C = 1, 2, 4, 8, 16`), Variant C scales up to **`7.62` cores** (`provider-nat10`, `3,309.4 req/s`, `0` Gen-2 GC), while Baseline B stays pinned at **`1.04–1.06` cores** (`20.7 req/s`, P99 `1,729.6 ms`, `281` Gen-2 GC). With shared CPU MiniLM inference, Variant C peaks at **`C = 4`** (`203.0` vs. `17.0 req/s`, **`11.94×`**).

![Phase 2C: Concurrent Throughput vs. Concurrency](docs/figures/phase2c/fig1_throughput_vs_concurrency.png)

---

## Open-Loop Serving & Sustainable Capacity

Under independent fixed and Poisson arrivals with bounded queues and deadlines, Baseline B collapses past `15–25 req/s` with timeout storms (`up to 60%`) and Gen-2 GC pauses freezing even the in-process pacer (`gd99 = 109–1,109 ms`). Variant C delivers **`150.0×`** (`provider-nat10`), **`40.0×`** (`provider-adv10`), **`6.0×`** (`provider-sparse0p1`), **`13.3×`** (`mem0-real-nat10`), and **`11.3×`** (`mem0-real-adv10`) higher sustainable capacity — with **`0.0%` timeouts across all 220 runs**.

![Phase 2D: Sustainable Open-Loop Throughput Capacity](docs/figures/phase2d/fig6_sustainable_capacity.png)

![Phase 2D: Offered Load vs. Completed-in-Deadline Throughput](docs/figures/phase2d/fig1_offered_vs_completed_throughput.png)

---

## Correctness, Compatibility & Methodology

- **Correctness:** **`0`** errors, timeouts (non-overload), oracle, payload, isolation, score, scope, or duplicate violations across all `663,913` executed primary calls (see [CONSOLIDATED_RESEARCH_RESULTS.md](docs/CONSOLIDATED_RESEARCH_RESULTS.md#6-correctness-negative-controls--observed-anomalies) for the two documented Phase 2B oracle notes and unfiltered tail noise).
- **Async compatibility:** Historical Phase 1C-H3 timeout did **not** reproduce in the clean single venv; Original, B, and C all passed `21/21` non-langchain async/metadata tests, `5/5` search tests, and 16-way `AsyncMemory.search()` on real FAISS. Three optional `langchain-core` tests fail identically on all three variants.
- **Methodology:** Counterbalanced independent subprocesses (`N = 5`, `df = 4` for Phases 2A–2D; `N = 3` for Phase 1C-G v2), pinned single-thread BLAS/OMP/MKL/PyTorch, offline CPU `all-MiniLM-L6-v2`, network blocked, dual SHA-256 checksums on every compressed archive.

---

## Reproduction Instructions

External dependencies **not** bundled in this repository: pinned Mem0 checkout (`01e71093...`), synthetic corpus/embeddings (`memory-records.jsonl`, `embeddings-10000.npz`), and Hugging Face `all-MiniLM-L6-v2` cache (`HF_HUB_OFFLINE=1`). Full setup and pinned requirements are documented in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

```sh
# Regenerate Phase 2D summary, manifest verification, and figures from committed archives
python experiments/phase2d/analyze_phase2d.py
python experiments/phase2d/generate_phase2d_figures.py
```

---

## Research Artifact Index

- **Canonical record:** [docs/CONSOLIDATED_RESEARCH_RESULTS.md](docs/CONSOLIDATED_RESEARCH_RESULTS.md) · **Critical review (1–2B):** [docs/consolidated_scientific_review.md](docs/consolidated_scientific_review.md)
- **Phase reports:** [Phase 1C-G](docs/METHODOLOGY.md) · [Phase 2A](docs/phase2a_tail_latency_report.md) · [Phase 2B](docs/phase2b_performance_boundaries_report.md) · [Phase 2C](docs/phase2c_concurrent_retrieval_report.md) · [Phase 2D](docs/phase2d_queueing_saturation_report.md)
- **Complete figure collection (21 monochrome PNGs):** [Phase 2A](docs/figures/phase2a/) · [Phase 2B](docs/figures/phase2b/) · [Phase 2C](docs/figures/phase2c/) · [Phase 2D](docs/figures/phase2d/)
- **Scripts & raw archives:** `experiments/{phase1c,phase2a,phase2b,phase2c,phase2d}/` · `results/{phase1c,phase2a,phase2b,phase2c,phase2d}/`
- **Governance & metadata:** [PUBLICATION_CLAIMS.md](docs/PUBLICATION_CLAIMS.md) · [RELEASE_MANIFEST.md](RELEASE_MANIFEST.md) · [PUBLICATION_READINESS.md](PUBLICATION_READINESS.md) · [docs/LIMITATIONS.md](docs/LIMITATIONS.md) · [docs/UPSTREAM_CONTRIBUTION.md](docs/UPSTREAM_CONTRIBUTION.md)

---

## Limitations

Single consumer laptop (`i5-13450HX`, hybrid P/E-cores); synthetic `1k`/`10k` immutable read-only workloads; concurrent mutation safety **not** established (`search()`/`insert()` do not acquire `self._lock`); GIL contention inferred from core scaling and GC rather than directly traced; Phase 2D's in-process pacer paused during Baseline B's Gen-2 GC (tracked separately as `gen_delay_ms`); isolated unfiltered bypass tail noise (`N = 5`, no multiplicity correction); async compatibility verified only within tested scope. See [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Upstream Attribution, Citation & License

Cite via [CITATION.cff](CITATION.cff). Original project materials owned and authorized by Athul V.R. are licensed under [Apache-2.0](LICENSE); Mem0-derived patches follow upstream Apache-2.0 terms and notices ([docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md)). Recall-correction credit belongs to [PR #7103](https://github.com/mem0ai/mem0/pull/7103) and [PR #7067](https://github.com/mem0ai/mem0/pull/7067). No upstream PR has been submitted or accepted.
