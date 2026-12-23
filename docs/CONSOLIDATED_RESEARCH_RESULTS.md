# Consolidated Research Results — MemO-LazyRetrieval (Phases 1–2D)

**Repository:** `https://github.com/Athullvr/MemO-LazyRetrieval`  
**Author:** Athul V.R.  
**Status:** Complete experimental record covering all planned Mem0-LazyRetrieval phases (Phase 1C-G v2, Phase 2A, Phase 2B, Phase 2C, Phase 2D).  
**Pinned Mem0 Commit:** `01e71093f862b7a76d83384433f7be3a955da06e`  
**Frozen Optimization Patch:** [1cf-lazy-materialization.patch](../experiments/phase1c/1cf-lazy-materialization.patch) (SHA-256 `aea9ddaf9d4bb21b47c016fc244f4f1b19c32dc0afca69f7aad9b1c759ace4fe`, unchanged across all phases)

> **Claim boundary:** Every measurement in this record was collected on a single consumer laptop CPU host (`13th Gen Intel Core i5-13450HX`, 16 logical CPUs, Linux, Python 3.12.16) against synthetic read-only corpora (`1,000` and `10,000` records, immutable index). **Baseline B** is a **reconstruction** of the provider recall correction proposed in Mem0 [PR #7103](https://github.com/mem0ai/mem0/pull/7103) by xu-jia-ming on pinned Mem0 `01e71093...` (not a released Mem0 version or exact PR checkout). No upstream acceptance, merge, concurrent write safety, or production-wide performance improvement is claimed.

---

## 1. Original Research Objective & Optimization Discovery

Mem0 [issue #6998](https://github.com/mem0ai/mem0/issues/6998) documented that fetching only `2 * top_k` FAISS nearest neighbors prior to metadata filtering drops eligible matches ranked deeper in the index. [PR #7103](https://github.com/mem0ai/mem0/pull/7103) (xu-jia-ming) and [PR #7067](https://github.com/mem0ai/mem0/pull/7067) (rajatnagda45) proposed searching the full index (`fetch_k = ntotal`) to restore exact recall. Full credit for the recall correction belongs to those contributors.

However, under the reconstructed full-index baseline (**Baseline B**), `FAISS.search` eagerly constructs an `OutputData` Pydantic object and performs a **shallow** dictionary copy (`payload.copy()`) for *every* ranked candidate in the index before applying metadata filters and truncating to `top_k`. For `10,000` records and `top_k = 10`, **9,990 objects and shallow copies are constructed and immediately discarded**.

**Variant C (lazy materialization)** preserves the exact full-index FAISS search and filter predicate logic, but evaluates metadata filters on existing docstore references in rank order and allocates `OutputData` + `payload.copy()` **only for accepted results**, stopping once `top_k` matches are collected.

---

## 2. Baseline Provenance & Frozen Artifacts

| Component | Source / SHA-256 | Role |
|---|---|---|
| Pinned Mem0 base commit | `01e71093f862b7a76d83384433f7be3a955da06e` | Common upstream base (original `faiss.py`: `d3ea8cf2240bd9d3c4a8a33b222350297e2dc11bffc3ddddf80d6b06df5e159d`) |
| Baseline B (`pr7103`) | [pr7103-provider.patch](../experiments/phase1c/pr7103-provider.patch) → `faiss.py` `5fd5b5190c8f94b2403d8841b58ed97b3893d8ba6754ccd14f28855a7efab7d5` | Reconstructed full-index recall correction (eager materialization) |
| Variant C (`lazy`) | [1cf-lazy-materialization.patch](../experiments/phase1c/1cf-lazy-materialization.patch) (`aea9ddaf...`) → `faiss.py` `fad20340301a1c3c55e9919ae6a6afe2ddacb94180650ab2bc85aef19350007e` | Baseline B + lazy result materialization |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` rev `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Local CPU offline inference (`HF_HUB_OFFLINE=1`) |
| Synthetic corpus & vectors | `memory-records.jsonl` (`4fcb6611...`), `embeddings-10000.npz` (`ea5fbda3...`) | Unbundled local artifacts generated in Phase 1C-G |

Branch ancestry is strictly linear and preserved intact:  
`bebbcb3` (Phase 1 `main`) → `6923280` (`research/phase2a-tail-latency`) → `36aa47f` (`research/phase2b-performance-boundaries`) → `882c96e` (`research/phase2c-concurrent-retrieval`) → `4c88ab1` (`research/phase2d-queueing-saturation`).

---

## 3. Consolidated Measurement Accounting (Phases 1–2D)

Every primary experiment uses counterbalanced paired subprocesses, explicit warm-up calls excluded from timing, pinned single-thread native libraries (`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`), network denial, and independent filtered NumPy oracle verification. No pilots, legacy runs, or failed drafts are double-counted.

| Phase | Regime | Checkpoint | Config Pairs | Reps | Offered / Requested | Executed Calls | Diag / Probes | Correctness Violations |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Phase 1C-G v2** | Initial validation (`1k, 10k`; provider, cached, real) | `bebbcb3` | 14 | 3 | 8,400 | 8,400 | — | 0 |
| **Phase 2A** | Sequential tail latency & GC diagnosis (`1k, 10k`) | `6923280` | 10 | 5 | 100,000 | 100,000 | 7,600* | 0 |
| **Phase 2B** | Boundary sweeps (selectivity, `top_k`, payload/keys, `Memory.search`) | `36aa47f` | 35 | 5 | 70,000 | 70,000 | 1,160† | 0 |
| **Phase 2C** | Closed-loop concurrent (`C = 1, 2, 4, 8, 16`) & async audit | `882c96e` | 35 | 5 | 44,000 | 44,000 | — | 0 |
| **Phase 2D** | Open-loop serving, queueing & saturation (fixed + Poisson) | `4c88ab1` | 44 | 5 | 709,992 | 441,513‡ | — | 0 |
| **Total (Primary)** | **Non-double-counted across all 5 phases** | — | **138** | **3–5** | **932,392** | **663,913** | **8,760** | **0** |

*\*Phase 2A diagnostics: 24 GC-callback / GC-disabled runs × 300 calls (`7,200`) + 4 stage-instrumentation runs × 100 calls (`400`) = `7,600`.*  
*†Phase 2B probes: 58 `tracemalloc` / shallow-copy / predicate / FAISS probes (29 configs × 2 variants × 20 queries = `1,160`).*  
*‡Phase 2D explicit request accounting (`709,992` offered): **`436,787` `completed_ok`** + **`4,726` `timeout_exec`** (= **`441,513` executed retrieval calls**), **`263,808` `rejected`** (bounded queue overload shedding), **`4,671` `timeout_queue`** (deadline expired prior to execution), **`0` `error`**, **`0` `unfinished`**.*

---

## 4. Reconciled Headline Findings

All ratios below were verified directly from the retained summary JSON files. **Pooled ratios** (descriptive aggregates across calls) are explicitly distinguished from **paired process-level geometric-mean ratios** (`N = 5` independent processes, Student-t `df = 4`, `t_crit = 2.776`).

| Headline Finding | Exact Value (Source) | Metric Type & Boundary Conditions |
|---|---|---|
| Initial provider P50 speedup | **`16.29×`** (`16.2857×`, `25.586 → 1.571 ms`, [1cg2-summary.json](../results/phase1c/1cg2-summary.json)) | Pooled median ratio (3 × 100 calls), `provider` 10k natural, 10% eligible, `top_k=10` |
| Traced Python peak allocation reduction | **`98.36%`** (`7,880,957 → 129,261 B`, [1cg-allocation-10000-natural-b.json](../results/phase1c/1cg-allocation-10000-natural-b.json) / [c](../results/phase1c/1cg-allocation-10000-natural-c.json)) | `tracemalloc` peak above start (not RSS / FAISS native), `OutputData` + `dict.copy()`: `10,000 → 10` |
| Max Phase 2B provider P50 speedup | **`32.52×`** `[30.68×, 34.47×]` (pooled `32.18×`, [phase2b/summary.json](../results/phase2b/summary.json)) | Paired geo-mean (`N=5`), `C_keys_64_nested10k` (64 keys + 10 KB nested, 10k natural, `top_k=10`) |
| Max Phase 2C provider throughput gain | **`159.99×`** `[150.26×, 170.36×]` (`20.7 → 3,309.4 req/s`, [phase2c/summary.json](../results/phase2c/summary.json)) | Paired geo-mean (`N=5`), closed-loop `provider-nat10`, `C = 16` threads |
| Max Phase 2C `Memory.search` throughput gain | **`11.94×`** `[10.68×, 13.33×]` (`17.0 → 203.0 req/s`, [phase2c/summary.json](../results/phase2c/summary.json)) | Paired geo-mean (`N=5`), closed-loop `mem0-real-nat10`, `C = 4` threads (shared CPU MiniLM) |
| Max Phase 2D sustainable provider capacity | **`150.0×`** (`20 → 3,000 req/s`; peak `4,433.5 req/s`, [phase2d/summary.json](../results/phase2d/summary.json)) | Max tested rate meeting all 6 median sustainability criteria (`provider-nat10-fixed-w16`, `cap=64`, `dl=1.0 s`) |
| Max Phase 2D sustainable `Memory.search` capacity | **`13.3×`** (`15 → 200 req/s`; peak `212.7 req/s`, [phase2d/summary.json](../results/phase2d/summary.json)) | Max tested rate meeting all 6 median sustainability criteria (`mem0-real-nat10-fixed-w4`, `cap=32`, `dl=1.5 s`) |

*Important qualification:* Do **not** summarize these as "160× faster Mem0". The `159.99×` / `150.0×` figures apply strictly to **provider-only FAISS retrieval** with 10% natural eligibility at 16 threads under a reconstructed full-index baseline; end-to-end `Memory.search` with local CPU MiniLM yields **`3.20×–3.40×`** sequential P50, **`11.94×`** closed-loop throughput (`C=4`), and **`13.3×`** sustainable open-loop capacity (`W=4`).

---

## 5. Phase-by-Phase Synthesis & Cross-Phase Replication

### 5.1 Phase 1C-G v2 — Initial Sequential Validation (`8,400` calls, `bebbcb3`)
- Full report: [METHODOLOGY.md](METHODOLOGY.md) | Summary: [1cg2-summary.json](../results/phase1c/1cg2-summary.json)
- `provider` 10k natural: P50 `25.586 → 1.571 ms` (`16.29×`); 10k adversarial: `25.817 → 2.406 ms` (`10.73×`).
- `mem0-real` 10k natural: P50 `34.868 → 10.884 ms` (`3.20×`); 10k adversarial: `35.315 → 12.247 ms` (`2.88×`).
- Unfiltered negative controls (`provider` 1k/10k): `0.0530/0.0537 ms` (`0.99×`) and `0.6583/0.6762 ms` (`0.97×`).

### 5.2 Phase 2A — Tail Latency, Allocation & GC Diagnosis (`100,000` primary + `7,600` diag, `6923280`)
- Full report: [phase2a_tail_latency_report.md](phase2a_tail_latency_report.md) | Summary: [phase2a/summary.json](../results/phase2a/summary.json)
- **Cross-phase replication:** 10k natural `provider` P50 (`30.536 → 1.803 ms`, paired `16.62× [15.12, 18.27]`, pooled `16.94×`) and `mem0-real` P50 (`36.979 → 10.881 ms`, paired `3.34× [3.26, 3.42]`, pooled `3.40×`) closely replicated Phase 1C-G v2.
- **Tail latency (paired `N=5`):** `provider-10k-natural` P95 **`37.80×`** `[34.01, 42.00]`, P99 **`35.23×`** `[32.33, 38.38]`; `mem0-real-10k-natural` P95 **`16.50×`** `[15.98, 17.04]`, P99 **`16.99×`** `[15.88, 18.17]`.
- **GC findings:** Baseline B triggered `222–421` Gen-2 collections (`50,947–51,333` Gen-0) per 1,000 10k calls with `collected = 0`, `uncollectable = 0`; Variant C triggered **`0` Gen-2** (`1–10` Gen-0). In GC-tracked diagnostics (`7,200` calls), per-call latency vs. summed GC callback duration correlated at `r = 0.998–1.000` and **15/15 (100%)** of calls ≥ P95 overlapped a Gen-2 cycle. Disabling GC solely for diagnosis dropped B's `mem0-real` 10k natural P99 from `210.2–212.1 ms → 36.1–44.6 ms` while C barely shifted (`12.94–13.20 → 12.69–14.70 ms`).

### 5.3 Phase 2B — Performance Boundaries (`70,000` primary + `1,160` probes, `36aa47f`)
- Full report: [phase2b_performance_boundaries_report.md](phase2b_performance_boundaries_report.md) | Summary: [phase2b/summary.json](../results/phase2b/summary.json)
- **Filter selectivity (`0% → 100%`, nonempty filter, `10k` provider):** Paired P50 speedups spanned **`4.64×`** (`0.1%` adv, scanning median `9,836`) and **`4.93×`** (`0%` empty, scanning `10,000`) up to **`18.15×`** (`100%` filtered) and **`18.80×`** (`50%` natural); P99 **`9.23×–39.75×`**. **No filtered crossover point was observed.**
- **`top_k` sensitivity (`1 → 100`):** Monotonic moderation as expected (`10%` natural P50: `20.71× → 17.50× → 15.39× → 11.49×`); insufficient-match (`0.1%`, `k=50/100`) still **`4.70×–4.77×`** P50 / **`10.90×–10.91×`** P99.
- **Scan depth:** Across 20 filtered Stage A–B configs, Variant C P50 correlated linearly with `_apply_filters` calls (`r = 0.991`).
- **Shallow-copy payload semantics:** Blob size `0 B → 4,096 B` (8 keys) left `tracemalloc` peak identical (`7.89 MB` B vs. `0.13 MB` C). Top-level keys `4 → 16 → 64` scaled B's peak `3×` (`7.01 → 9.81 → 21.01 MB`) and P50 to `77.81 ms` (`88.80 ms` with 10 KB nested dict, **`32.52×`** paired P50 speedup), while C stayed at `2.49–2.76 ms` (`0.13–0.15 MB`).
- **Stage D (`Memory.search` boundaries):** All 6 configs yielded **`2.30×–3.40×`** P50 and **`7.50×–13.67×`** P99 paired speedups (`B gc2 = 219–220` vs. `C gc2 = 0`).

### 5.4 Phase 2C — Closed-Loop Concurrent Retrieval & Async Compatibility (`44,000` calls, `882c96e`)
- Full report: [phase2c_concurrent_retrieval_report.md](phase2c_concurrent_retrieval_report.md) | Summary: [phase2c/summary.json](../results/phase2c/summary.json) | Async logs: [async_compat/summary.json](../results/phase2c/async_compat/summary.json)
- **Provider scaling (`C = 1 → 16`):**
  - `nat10`: C scaled `623.4 → 3,309.4 req/s` (`1.00 → 7.62` cores, `0` Gen-2 GC); B regressed `23.7 → 20.7 req/s` (`0.99 → 1.06` cores, `281–335` Gen-2 GC, P99 `74.6 → 1,729.6 ms`). Paired **`C/B` throughput**: `123.98× [106.05, 144.93]` at `C=8` (reproducing ~130×) and **`159.99× [150.26, 170.36]`** at `C=16` (all 5/5 runs > 130×).
  - `adv10` (`C=16`): `743.5` vs. `20.4 req/s` (`36.35×`, `2.48` vs. `1.06` cores).
  - `sparse0p1` (`C=16`): `248.4` vs. `22.8 req/s` (`10.89×`, `1.39` vs. `1.06` cores).
- **`mem0-real` w/ shared CPU MiniLM:** Variant C peaked at **`C = 4`**: `nat10` `203.0` vs. `17.0 req/s` (**`11.94× [10.68, 13.33]`**), `adv10` `165.0` vs. `16.9 req/s` (`9.76×`), `sparse0p1` `101.6` vs. `16.6 req/s` (`6.14×`). Shared CPU embedding inference caps C ~10× below `provider`.
- **Async compatibility:** Historical Phase 1C-H3 timeout did **not** reproduce in the clean single virtualenv (`/tmp/phase2a-venv`). Original, B, and C all passed `21/21` non-langchain async/metadata tests (`< 1 s`), `5/5` `test_memory.py -k search`, and 16-way `AsyncMemory.search()` on real FAISS (`8.5 ms` C vs. `15.3 ms` B vs. `13.0 ms` orig). Three `test_async_procedural_memory_*` tests failed identically on all 3 variants due to missing optional `langchain-core`.

### 5.5 Phase 2D — Open-Loop Serving, Queueing & Saturation (`709,992` offered / `441,513` executed, `4c88ab1`)
- Full report: [phase2d_queueing_saturation_report.md](phase2d_queueing_saturation_report.md) | Summary: [phase2d/summary.json](../results/phase2d/summary.json)
- **Sustainable capacity (max tested rate passing all 6 median criteria, `N=5`):**
  - `provider-nat10-fixed-w16`: B **`20`** vs. C **`3,000 req/s`** (`4,000` had `99.66%` completion, `R99=23.1 ms`, failing only `growth_slope <= 1.0`) — **`150.0×`** (`peak: 20.0 → 4,433.5 req/s`, **`221.7×`**).
  - `provider-nat10-poisson-w16`: B **`25`** (pooled `TO=1.2%`, `R99=1,004.1 ms`) vs. C **`3,000 req/s`** — **`120.0×`**.
  - `provider-adv10-fixed-w4`: B **`20`** vs. C **`800 req/s`** — **`40.0×`** (`peak: 22.8 → 919.9 req/s`).
  - `provider-sparse0p1-fixed-w4`: B **`25`** vs. C **`150 req/s`** — **`6.0×`** (`peak: 23.0 → 227.7 req/s`).
  - `provider-unfiltered-fixed-w16`: B **`7,000`** vs. C **`7,000 req/s`** — **`1.0×`**.
  - `mem0-real-nat10-fixed-w4`: B **`15`** vs. C **`200 req/s`** — **`13.3×`** (`peak: 16.2 → 212.7 req/s`).
  - `mem0-real-nat10-poisson-w4`: B **`15`** vs. C **`180 req/s`** — **`12.0×`**.
  - `mem0-real-adv10-fixed-w4`: B **`15`** vs. C **`170 req/s`** — **`11.3×`** (`peak: 14.5 → 186.8 req/s`).
- **Overload & GC amplification:** Past `15–25 req/s`, Baseline B collapsed into timeout storms (`up to 60%`), goodput drop (`20.0 → 8.0–9.8 req/s`), and in-process pacer stalls (`gd99 = 109–1,109 ms`) during stop-the-world Gen-2 GC pauses (`20–152` per config). Variant C triggered **`0` Gen-2 GC** and **`0.0%` timeouts across all 220 runs**, shedding excess arrivals smoothly via bounded rejection (`R99 <= 24.1 ms` `provider-nat10`, `<= 197.8 ms` `mem0-real`).

---

## 6. Correctness, Negative Controls & Observed Anomalies

- **Zero correctness failures** across all **`663,913`** executed primary calls (`0` oracle, payload, isolation, score, out-of-scope, or duplicate violations; exact-order and boundary float32 tie-equivalent counts preserved per phase).
- **Documented Phase 2B oracle adjustments (no silent exclusions):**
  1. Float32 tie tolerance widened from `1e-7` to `1e-6` in Phase 2B (`A_sel_50pct_nat_k10`, query 9, 1-ULP `1.192e-7` BLAS/FAISS rounding). Earlier phases passed under stricter `1e-7`.
  2. `mem0-real` oracle mirrors Mem0's `threshold=0.0` filter (`sims >= 0.0`) after `D_mem0_0p1pct_adv_k100` exposed 1–4 eligible adversarial records with negative cosine scores (`min = -0.136`).
- **Unfiltered negative-control anomalies (identical bypass code path in B and C):**
  - Phase 2B `A_unfiltered_k10` P99: `0.89× [0.80, 0.99]` (`0.84` vs. `0.94 ms`).
  - Phase 2C `provider-unfiltered-c4`: P95 `0.58× [0.38, 0.87]` (`1.4` vs. `3.1 ms`), P99 `0.74× [0.57, 0.97]` (`2.6` vs. `3.5 ms`).
  - Phase 2D `provider-unfiltered-fixed-w16-r7000`: B had transient burst rejections on 2/5 runs (`run3: 217`, `run4: 14`; pooled `0.4%`, `R99=7.2 ms`) vs. `0/5` on C (`R99=3.2 ms`); paired throughput `1.006× [0.990, 1.022]` and P99 `1.81× [0.65, 5.06]` span `1.00×`.
  - **Interpretation:** Because both variants execute the identical bypass branch (`return self._parse_output(...)`), these isolated cells reflect small-sample (`N = 5`) tail noise without multiplicity correction rather than an algorithmic penalty.

---

## 7. Limitations & Unresolved Scientific Questions

- **Single consumer host:** Hybrid P/E-core laptop (`i5-13450HX`); thermal drift and unadjusted multiplicity (`N = 5`, `df = 4`) apply. External server hardware validation is not yet performed.
- **Synthetic immutable workloads:** Read-only `1k` and `10k` corpora; **no** concurrent mutation safety (`search()` and `insert()` in `mem0/vector_stores/faiss.py` do **not** acquire `self._lock`).
- **GIL contention hypothesis:** Multi-core scaling divergence (`1.06` vs. `7.62` cores) is strongly consistent with GIL serialization of Python materialization/GC vs. native FAISS GIL release, **but GIL wait timers were not directly traced**.
- **In-process pacer:** Phase 2D's pacer shared a process with the server and froze during Baseline B's Gen-2 GC pauses (explicitly separated as `gen_delay_ms`). An external-process load generator would isolate arrival scheduling completely.
- **Test/compatibility gaps:** `test_search_with_filters` mocks private `_parse_output()`, bypassed by lazy filtering; 3 `test_async_procedural_memory_*` tests require optional `langchain-core`. Async compatibility is established only within the tested scope.
- **Unresolved questions for future work:** `100k–1M` scaling behavior, real user memory traces, HNSW/IVF approximate indexes, read/write locking overhead, direct GIL/futex tracing, and external server-grade CPU benchmarking.

---

## 8. Supporting Reports, Figures & Manifests

| Phase | Report | Raw Manifest (Integrity) | Summary JSON | Figures |
|---|---|---|---|---|
| Phase 1C-G v2 | [METHODOLOGY.md](METHODOLOGY.md) | [1cg2-environment.json](../results/phase1c/1cg2-environment.json) (`84/84` OK) | [1cg2-summary.json](../results/phase1c/1cg2-summary.json) | Mermaid in README |
| Phase 2A | [phase2a_tail_latency_report.md](phase2a_tail_latency_report.md) | [environment_manifest.json](../results/phase2a/environment_manifest.json) (`124/124` dual-SHA) | [summary.json](../results/phase2a/summary.json) | [figures/phase2a/](figures/phase2a/) (5 PNGs) |
| Phase 2B | [phase2b_performance_boundaries_report.md](phase2b_performance_boundaries_report.md) | [environment_manifest.json](../results/phase2b/environment_manifest.json) (`350/350` dual-SHA) | [summary.json](../results/phase2b/summary.json) | [figures/phase2b/](figures/phase2b/) (5 PNGs) |
| Phase 2C | [phase2c_concurrent_retrieval_report.md](phase2c_concurrent_retrieval_report.md) | [environment_manifest.json](../results/phase2c/environment_manifest.json) (`350/350` dual-SHA) | [summary.json](../results/phase2c/summary.json) | [figures/phase2c/](figures/phase2c/) (5 PNGs) |
| Phase 2D | [phase2d_queueing_saturation_report.md](phase2d_queueing_saturation_report.md) | [environment_manifest.json](../results/phase2d/environment_manifest.json) (`440/440` dual-SHA) | [summary.json](../results/phase2d/summary.json) | [figures/phase2d/](figures/phase2d/) (6 PNGs) |
| Critical Review | [consolidated_scientific_review.md](consolidated_scientific_review.md) | — | — | Phases 1–2B audit |
