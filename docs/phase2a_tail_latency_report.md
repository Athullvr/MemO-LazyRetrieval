# Phase 2A: Tail Latency Characterization of Lazy Materialization in Mem0 FAISS

**Branch:** `research/phase2a-tail-latency` (branched from published release commit `bebbcb338812bbedfe8de767f4e3843dde2c83a7`)  
**Status:** Complete — local research branch only (`main` and upstream unchanged)  
**Primary measurements:** **100,000 timed requests** (20 configurations × 5 independent processes × 1,000 measured calls per process, after 20 warm-up calls per process)  
**Separate diagnostics:** 24 GC-callback / GC-disabled runs (7,200 calls) + 4 stage-level instrumentation runs (400 calls)

> **Scope & interpretation:** All results are single-host synthetic CPU measurements using the pinned Phase 1C-G corpus and local `all-MiniLM-L6-v2` embeddings. Baseline **B** is the reconstructed PR #7103 full-index recall correction on pinned Mem0 commit `01e71093f862b7a76d83384433f7be3a955da06e`; Variant **C** adds lazy result materialization (`experiments/phase1c/1cf-lazy-materialization.patch`). Sequential service rate (`1000 / mean_ms`) is **not** concurrent throughput. No production-wide performance claim is made.

---

## 1. Executive Summary

Lazy result materialization (Variant C) eliminates both the direct Python object-construction cost and an unexpected **indirect cyclic garbage-collection (GC) tail amplification** in Baseline B:

- Across **all 8 filtered configurations**, Variant C reduces P50, P95, and P99 latency with every process-level 95% confidence interval lying strictly above 1.0×.
- On **10,000-record filtered FAISS provider retrieval**, Variant C achieves:
  - Natural: **P95** `83.481 → 2.330 ms` (**37.80×** geometric-mean paired speedup, 95% CI `[34.01×, 42.00×]`), **P99** `86.066 → 2.589 ms` (**35.23×**, `[32.33×, 38.38×]`).
  - Adversarial: **P95** `84.613 → 4.587 ms` (**18.38×**, `[16.81×, 20.10×]`), **P99** `89.470 → 5.134 ms` (**17.54×**, `[15.76×, 19.51×]`).
- On **10,000-record end-to-end `Memory.search` with real CPU MiniLM inference**, Variant C achieves:
  - Natural: **P95** `196.593 → 11.900 ms` (**16.50×**, `[15.98×, 17.04×]`), **P99** `210.236 → 12.244 ms` (**16.99×**, `[15.88×, 18.17×]`).
  - Adversarial: **P95** `206.546 → 16.064 ms` (**13.28×**, `[12.23×, 14.43×]`), **P99** `213.219 → 17.264 ms` (**12.74×**, `[11.18×, 14.51×]`).
- **Root cause of Baseline B's long tails:** Constructing 10,000 `OutputData` objects and copying 10,000 nested payload dicts per query spikes Python's container allocation counter past GC thresholds (`[700, 10, 10]`), triggering **50,947–51,333 gen-0** and **222–421 gen-2 full-heap GC collections per 1,000 calls** while collecting **0** cyclic objects. Inside `Memory.search`, the larger live heap (PyTorch/SentenceTransformers) amplifies each gen-2 pause from ~50 ms (provider-only) to ~165 ms.
- **Controlled causal intervention:** Disabling cyclic GC solely as a diagnostic collapses Baseline B's P99 from `210.2–212.1 ms` → `36.1–44.6 ms` (`Memory.search` 10k natural) and `90.1–93.0 ms` → `24.8–24.9 ms` (provider 10k adversarial), while leaving Variant C virtually unchanged. Pearson correlation between per-call latency and measured GC stop-the-world pause duration is **`r = 0.998–1.000`** across all 6 Baseline B GC-tracked runs; **15/15 (100%)** of calls ≥ P95 coincided with a gen-2 collection.
- **Correctness & negative controls:** Across all 100,000 primary calls: **0 errors, 0 timeouts, 0 oracle failures, 0 payload mismatches, 0 score failures (provider), 0 out-of-scope results, 0 duplicates** (`77,500` exact-order, `22,500` boundary tie-equivalent). Unfiltered negative controls show parity: 10k unfiltered `B/C` P50 `0.442 / 0.445 ms` (speedup `1.01×`, 95% CI `[0.91×, 1.12×]`).

---

## 2. Experimental Design & Controls

| Parameter | Value |
|---|---|
| Corpus & embeddings | Verified Phase 1C-G artifacts (`memory-records.jsonl` SHA-256 `4fcb6611...`, `embeddings-10000.npz` SHA-256 `ea5fbda3...`) |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` rev `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, CPU only, offline (`HF_HUB_OFFLINE=1`) |
| Mem0 source | Pinned commit `01e71093f862b7a76d83384433f7be3a955da06e`; B SHA-256 `5fd5b519...`, C SHA-256 `fad20340...` |
| Dataset sizes / eligibility / top-k | 1,000 and 10,000 records; 10% eligible (`user_id="target"`); `top_k=10` |
| Candidate layouts | `natural` (seeded random cohort) and `adversarial` (lowest global similarity cohort) |
| Retrieval modes | `provider` (`FAISS.search` only) and `mem0-real` (public `Memory.search` including CPU MiniLM inference & formatting) |
| Negative control | Unfiltered `provider` search (`filter_mode="none"`) at 1,000 and 10,000 records |
| Repetitions & calls | 5 independent subprocesses × (20 warm-ups + 1,000 timed calls = 50 shuffled passes over 20 queries) = 5,000 calls per variant/config |
| Order & isolation | Sequential execution (zero competing benchmark processes); B/C counterbalanced by `(config_index + run_index) mod 2` |
| Threads & network | `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`, `MEM0_TELEMETRY=false`, sockets monkeypatched to fail fast |
| GC configuration (primary) | `gc.collect()` once before warm-up; standard CPython cyclic GC (`[700, 10, 10]`) active during measurement |
| Hardware & software | `13th Gen Intel(R) Core(TM) i5-13450HX` (16 logical CPUs), `Linux-7.2.15-4-omarchy-x86_64-with-glibc2.44`, Python 3.12.16, NumPy 2.5.5, faiss-cpu 1.16.1, torch 2.16.0+cu132, sentence-transformers 5.7.0, pydantic 2.14.4 |
| Timing boundaries | Verification (oracle, payload equality, scores, scope, duplicates) runs **strictly outside** `time.perf_counter_ns()` |

CPU frequency, load average, and sysfs thermal zones were recorded at start and end of every subprocess in `results/phase2a/raw/*.json`. Full environment metadata and raw SHA-256 hashes are in [environment_manifest.json](../results/phase2a/environment_manifest.json).

---

## 3. Primary Results (100,000 Measured Requests)

All latency columns below are pooled across 5 independent processes (n = 5,000 calls per variant/config). **Uncertainty intervals** are computed exclusively over **N = 5 paired process-level summaries** (paired log-ratio Student-t, `df = 4`, `t_crit = 2.776`) so repeated requests within a process are never treated as IID.

### 3.1 Filtered & Unfiltered Latency Summary

| Config (10% elig., top-k=10) | Var | P50 (ms) | P90 (ms) | P95 (ms) | P99 (ms) | Mean (ms) | Std (ms) | IQR (ms) | Max (ms) | P99/P50 | Seq. Rate (req/s) | Gen-0 GC (total) | Gen-2 GC (total) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `provider-1k-natural` | B | 1.877 | 2.179 | 2.471 | 39.305 | 2.917 | 5.992 | 0.193 | 59.029 | 20.94× | 342.8 | 22,795 | 135 |
| `provider-1k-natural` | C | 0.163 | 0.180 | 0.186 | 0.211 | 0.164 | 0.015 | 0.016 | 0.644 | 1.29× | 6,084.7 | 5 | 0 |
| `provider-1k-adversarial` | B | 1.996 | 2.417 | 2.776 | 41.901 | 3.112 | 6.348 | 0.244 | 54.989 | 21.00× | 321.3 | 22,795 | 135 |
| `provider-1k-adversarial` | C | 0.264 | 0.366 | 0.405 | 0.448 | 0.269 | 0.072 | 0.082 | 0.858 | 1.70× | 3,722.9 | 5 | 0 |
| `provider-10k-natural` | B | 30.536 | 81.686 | 83.481 | 86.066 | 49.804 | 24.136 | 47.496 | 117.914 | 2.82× | 20.1 | 254,735 | 2,105 |
| `provider-10k-natural` | C | 1.803 | 2.212 | 2.330 | 2.589 | 1.835 | 0.265 | 0.302 | 4.157 | 1.44× | 544.8 | 5 | 0 |
| `provider-10k-adversarial` | B | 31.320 | 82.604 | 84.613 | 89.470 | 50.914 | 24.809 | 48.775 | 247.605 | 2.86× | 19.6 | 254,735 | 2,105 |
| `provider-10k-adversarial` | C | 2.936 | 4.339 | 4.587 | 5.134 | 3.126 | 0.784 | 1.046 | 6.849 | 1.75× | 319.9 | 5 | 0 |
| `mem0-real-1k-natural` | B | 11.824 | 12.467 | 12.639 | 13.270 | 12.708 | 11.476 | 0.696 | 167.816 | 1.12× | 78.7 | 22,890 | 30 |
| `mem0-real-1k-natural` | C | 9.912 | 10.537 | 10.741 | 11.173 | 9.914 | 0.545 | 0.712 | 19.499 | 1.13× | 100.9 | 50 | 0 |
| `mem0-real-1k-adversarial` | B | 12.696 | 13.637 | 14.035 | 16.798 | 13.531 | 11.911 | 1.130 | 180.185 | 1.32× | 73.9 | 22,890 | 30 |
| `mem0-real-1k-adversarial` | C | 10.477 | 11.392 | 11.678 | 12.550 | 10.284 | 1.019 | 1.441 | 15.687 | 1.20× | 97.2 | 50 | 0 |
| `mem0-real-10k-natural` | B | 36.979 | 181.514 | 196.593 | 210.236 | 69.625 | 62.701 | 7.207 | 255.883 | 5.69× | 14.4 | 256,665 | 1,110 |
| `mem0-real-10k-natural` | C | 10.881 | 11.728 | 11.900 | 12.244 | 10.846 | 0.623 | 0.793 | 14.011 | 1.13× | 92.2 | 50 | 0 |
| `mem0-real-10k-adversarial` | B | 40.285 | 203.343 | 206.546 | 213.219 | 75.732 | 67.224 | 3.911 | 232.759 | 5.29× | 13.2 | 256,665 | 1,110 |
| `mem0-real-10k-adversarial` | C | 13.501 | 15.381 | 16.064 | 17.264 | 13.568 | 1.471 | 2.015 | 27.059 | 1.28× | 73.7 | 50 | 0 |
| *Control:* `provider-1k-unfiltered` | B | 0.059 | 0.067 | 0.071 | 0.080 | 0.060 | 0.005 | 0.005 | 0.109 | 1.35× | 16,541.0 | 5 | 0 |
| *Control:* `provider-1k-unfiltered` | C | 0.060 | 0.071 | 0.076 | 0.098 | 0.063 | 0.013 | 0.008 | 0.581 | 1.62× | 15,959.0 | 5 | 0 |
| *Control:* `provider-10k-unfiltered` | B | 0.442 | 0.763 | 0.851 | 1.140 | 0.505 | 0.205 | 0.315 | 3.336 | 2.58× | 1,979.5 | 5 | 0 |
| *Control:* `provider-10k-unfiltered` | C | 0.445 | 0.765 | 0.852 | 1.115 | 0.506 | 0.196 | 0.304 | 1.610 | 2.51× | 1,976.5 | 5 | 0 |

*Note on `mem0-real-1k`:* Baseline B triggered `gc2=6` collections per 1,000 calls (`0.6%` of requests). Because the rate is below 1%, the resulting ~165 ms full-GC pauses sit just past P99 in `max` (`167.8–180.2 ms` vs. Variant C `15.7–19.5 ms`), explaining why B's `P99/P50` appears modest (`1.12–1.32×`) while its `std` (`11.5–11.9 ms`) is **12–21× higher** than Variant C (`0.55–1.02 ms`).

### 3.2 Process-Level Paired Speedups (B / C) & 95% Confidence Intervals (`N = 5` processes)

| Config | P50 Speedup [95% CI] | P95 Speedup [95% CI] | P99 Speedup [95% CI] | P99 Diff B−C (ms) [95% CI] |
|---|---:|---:|---:|---:|
| `provider-1k-natural` | 11.55× `[11.30, 11.81]` | 12.97× `[11.64, 14.45]` | **185.48×** `[170.55, 201.72]` | +38.67 `[+35.82, +41.51]` |
| `provider-1k-adversarial` | 7.53× `[6.22, 9.10]` | 7.90× `[6.43, 9.72]` | **104.01×** `[88.83, 121.78]` | +41.16 `[+38.87, +43.44]` |
| `provider-10k-natural` | 16.62× `[15.12, 18.27]` | **37.80×** `[34.01, 42.00]` | **35.23×** `[32.33, 38.38]` | +84.11 `[+80.83, +87.39]` |
| `provider-10k-adversarial` | 10.74× `[9.73, 11.86]` | **18.38×** `[16.81, 20.10]` | **17.54×** `[15.76, 19.51]` | +81.67 `[+76.78, +86.56]` |
| `mem0-real-1k-natural` | 1.19× `[1.17, 1.22]` | 1.18× `[1.14, 1.22]` | 1.18× `[1.13, 1.25]` | +2.05 `[+1.44, +2.66]` |
| `mem0-real-1k-adversarial` | 1.22× `[1.14, 1.31]` | 1.24× `[1.11, 1.39]` | 1.36× `[1.13, 1.63]` | +4.27 `[+2.01, +6.53]` |
| `mem0-real-10k-natural` | 3.34× `[3.26, 3.42]` | **16.50×** `[15.98, 17.04]` | **16.99×** `[15.88, 18.17]` | +189.32 `[+167.35, +211.28]` |
| `mem0-real-10k-adversarial` | 3.01× `[2.83, 3.20]` | **13.28×** `[12.23, 14.43]` | **12.74×** `[11.18, 14.51]` | +194.02 `[+187.26, +200.77]` |
| *Control:* `provider-1k-unfiltered` | 0.97× `[0.91, 1.05]` | 0.94× `[0.79, 1.12]` | 0.92× `[0.73, 1.15]` | −0.008 `[−0.031, +0.014]` |
| *Control:* `provider-10k-unfiltered` | 1.01× `[0.91, 1.12]` | 1.00× `[0.94, 1.06]` | 1.03× `[0.94, 1.12]` | +0.030 `[−0.071, +0.131]` |

Every unfiltered confidence interval spans `1.00×` (and `0.0 ms` difference), indicating no measurable regression on the unfiltered code path.

![Figure 1: P50, P95, and P99 Latency Comparison](figures/phase2a/fig1_percentile_comparison.png)

![Figure 2: Empirical Cumulative Latency Distributions](figures/phase2a/fig2_ecdf.png)

![Figure 3: Complementary CDF Highlighting Tail Latency](figures/phase2a/fig3_ccdf_tail.png)

![Figure 4: Per-Process P50–P99 Variation](figures/phase2a/fig4_per_process_variation.png)

---

## 4. Long-Tail Diagnosis (Separate Diagnostic Runs)

### 4.1 Python Cyclic GC Event Tracking & Causal GC-Disabled Intervention

24 separate diagnostic runs (`rounds=15`, 300 calls each) compared standard GC with `gc.callbacks` event logging against a **diagnostic-only** `gc.disable()` condition (never proposed for production).

| Diagnostic Run (10k, 300 calls) | Variant | GC Mode | P50 (ms) | P95 (ms) | P99 (ms) | P99/P50 | Gen-2 Events | Calls ≥ P95 w/ Gen-2 | GC Share of Time | Pearson `r` (lat vs GC) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `provider-10k-natural` r1 / r2 | B | default | 32.25 / 32.12 | 86.65 / 85.35 | 88.27 / 91.25 | 2.74 / 2.84× | 129 / 129 | 15/15 / 15/15 | 51.8% / 51.7% | 0.999 / 0.998 |
| `provider-10k-natural` r1 / r2 | B | **disabled** | 29.53 / 22.84 | **31.12 / 25.02** | **31.96 / 29.69** | 1.08 / 1.30× | 0 / 0 | — | — | — |
| `provider-10k-natural` r1 / r2 | C | default | 1.81 / 1.73 | 2.21 / 1.97 | 2.38 / 2.19 | 1.32 / 1.27× | 0 / 0 | 0/15 / 0/15 | 0.0% / 0.0% | n/a |
| `provider-10k-natural` r1 / r2 | C | **disabled** | 1.57 / 1.56 | 1.90 / 1.96 | 2.10 / 2.13 | 1.34 / 1.37× | 0 / 0 | — | — | — |
| `provider-10k-adversarial` r1 / r2 | B | default | 31.96 / 32.97 | 82.81 / 86.82 | 93.01 / 90.15 | 2.91 / 2.73× | 129 / 129 | 15/15 / 15/15 | 50.8% / 51.4% | 0.998 / 0.999 |
| `provider-10k-adversarial` r1 / r2 | B | **disabled** | 23.45 / 23.43 | **24.36 / 24.31** | **24.88 / 24.77** | 1.06 / 1.06× | 0 / 0 | — | — | — |
| `provider-10k-adversarial` r1 / r2 | C | default | 2.50 / 2.86 | 3.90 / 4.53 | 4.30 / 4.90 | 1.72 / 1.71× | 0 / 0 | 0/15 / 0/15 | 0.0% / 0.0% | n/a |
| `provider-10k-adversarial` r1 / r2 | C | **disabled** | 2.77 / 2.77 | 4.36 / 4.31 | 4.59 / 4.52 | 1.66 / 1.63× | 0 / 0 | — | — | — |
| `mem0-real-10k-natural` r1 / r2 | B | default | 41.89 / 42.13 | 208.27 / 209.79 | 210.15 / 212.06 | 5.02 / 5.03× | 66 / 66 | 15/15 / 15/15 | 53.9% / 54.0% | **1.000 / 1.000** |
| `mem0-real-10k-natural` r1 / r2 | B | **disabled** | 34.04 / 35.77 | **35.33 / 40.63** | **36.12 / 44.57** | 1.06 / 1.25× | 0 / 0 | — | — | — |
| `mem0-real-10k-natural` r1 / r2 | C | default | 11.82 / 11.73 | 12.65 / 12.47 | 12.94 / 13.20 | 1.10 / 1.13× | 0 / 0 | 0/15 / 0/15 | 0.0% / 0.0% | n/a |
| `mem0-real-10k-natural` r1 / r2 | C | **disabled** | 11.82 / 12.84 | 12.50 / 13.94 | 12.69 / 14.70 | 1.07 / 1.14× | 0 / 0 | — | — | — |

**Mechanism:** Even though Baseline B creates **zero reference cycles** (`gc_delta[i]["collected"] == 0` in every run), allocating 10,000 `OutputData` instances plus 10,000 copied nested payload dicts per call pushes CPython's allocation counter past threshold `700` ~51 times per query, escalating repeatedly to gen-2 full-heap scans. Those pauses account for **51–54% of total elapsed query time** in Baseline B and create the sharp bimodal step visible in Figures 2 and 5B. Even with GC disabled, Baseline B still spends **23–30 ms** (provider) and **34–36 ms** (`Memory.search`) vs. Variant C's **1.6–2.8 ms** (provider) and **11.8–12.8 ms** (`Memory.search`), confirming that both direct materialization overhead and cyclic-GC amplification contribute.

*Do not disable Python's cyclic GC in production:* doing so leaks genuinely cyclic objects elsewhere in an application. Lazy materialization removes the root trigger without touching GC policy.

![Figure 5: Diagnostic Analysis of Python Cyclic GC and Long-Tail Spikes](figures/phase2a/fig5_gc_diagnostics.png)

### 4.2 Stage Breakdown & Query-Dependent Scan Depth (`stage_diagnostics.json`)

*(Note: Wrapping `OutputData` with `unittest.mock.patch` inflates Baseline B's instrumented total time to ~91 ms, so only counts, un-wrapped native stage times, and Variant C correlations are interpreted here.)*

| Metric (10k, n = 100 instrumented calls) | B Natural | C Natural | B Adversarial | C Adversarial |
|---|---:|---:|---:|---:|
| Native `faiss.IndexFlatIP.search` P50 (ms) | 1.90 | 1.67 | 1.93 | 1.88 |
| `_apply_filters` calls (median) | 96 | 96 | 1,136 | 1,136 |
| `_apply_filters` P50 (ms) | 0.047 | 0.045 | 0.422 | 0.480 |
| `OutputData` constructions (median) | **10,000** | **10** | **10,000** | **10** |
| 10th eligible rank (min / median / max) | 28 / 96 / 166 | 28 / 96 / 166 | 53 / 1,136 / 3,440 | 53 / 1,136 / 3,440 |
| Pearson `r` (total latency vs. 10th eligible rank) | −0.125 | 0.144 | 0.108 | **0.938** |

Native FAISS exhaustive search latency is unchanged between B and C (`~1.7–1.9 ms`). In Variant C under the adversarial layout, remaining latency variation is strongly explained by per-query scan depth (`r = 0.938`, scanning between 53 and 3,440 ranked candidates to collect 10 matches), not GC.

---

## 5. Correctness Verification

Across all **100,000 primary timed requests** (50,000 B + 50,000 C):

- **Errors:** `0`
- **Timeouts:** `0`
- **Independent filtered NumPy oracle failures:** `0`
- **Payload/metadata equality failures:** `0`
- **Provider cosine score failures (`> 2e-5`):** `0`
- **Out-of-scope records returned:** `0`
- **Duplicate IDs returned:** `0`
- **Exact order:** `77,500`; **Boundary tie-equivalent:** `22,500` (identical counts across B and C for matched queries).

*Qualification:* `mem0-real` score comparisons against raw FAISS cosine scores are excluded because `Memory.search` reformats/transforms scores internally; IDs, order/ties, payloads, counts, and filter compliance were all verified.

---

## 6. Hypotheses Evaluation

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1:** Lazy materialization consistently reduces P95 and P99 latency relative to Baseline B | **ACCEPTED** (with 1k `mem0-real` nuance) | All 8 filtered configs show 95% CIs strictly > 1.0× for P95 and P99 (10k provider P95 `18.38–37.80×`, P99 `17.54–35.23×`; 10k `Memory.search` P95 `13.28–16.50×`, P99 `12.74–16.99×`). At 1k `Memory.search`, gen-2 frequency (`0.6%`) pushes Baseline B's ~165 ms spikes into `max` (`167.8–180.2 ms`) rather than P99 (`1.18–1.36×`). |
| **H2:** Improvement remains observable across candidate distributions and dataset sizes | **ACCEPTED** | Observed at both 1k and 10k and across both `natural` and `adversarial` layouts (adversarial reduces the speedup because Variant C must inspect more metadata predicates, median 1,136 vs. 96, still with `10.74×` P50 and `17.54×` P99 provider speedups at 10k). |
| **H3:** Python-side result construction and allocation overhead contribute to Baseline B's long tails | **ACCEPTED** (via two mechanisms) | Both direct construction cost (`23–30 ms` GC-off B vs. `1.6–2.8 ms` C) **and** indirect cyclic-GC amplification (0-object-collected gen-2 scans, `r = 0.998–1.000`, `51–54%` of elapsed time, eliminated by `gc.disable()`) drive Baseline B's tail cliff. |
| **H4:** No observable correctness regressions or substantial unfiltered-search overhead | **ACCEPTED** (within tested scope) | 0 failures across 100,000 primary calls; unfiltered controls at 1k (`0.97×`, CI `[0.91, 1.05]`) and 10k (`1.01×`, CI `[0.91, 1.12]`) show statistical parity. Async compatibility and inherited empty-payload filter behavior remain outside this study. |

---

## 7. Limitations

- **Single host & background noise:** One consumer laptop (`i5-13450HX`, Linux `7.2.15-4-omarchy`), loadavg ~1.3–3.4; one isolated OS spike reached `247.6 ms` on `provider-10k-adversarial-b-run2`.
- **Small process sample size (`N = 5`):** Paired Student-t intervals (`df = 4`) assume approximate normality of paired log-ratios and are descriptive, not asymptotic guarantees.
- **Synthetic workload & single selectivity:** Only 10% eligibility, `top_k = 10`, 20 repeated queries, one embedding model, and 1k/10k index sizes were measured. At much lower eligibility (e.g., 0.1% with adversarial ranking), Variant C must inspect more candidates (though it still avoids constructing rejected objects).
- **Sequential only:** No concurrent requests, queueing, lock contention, or mutation throughput was tested. Sequential service rate (`1000 / mean_ms`) is not concurrent throughput.
- **Inherited upstream caveats:** The baseline is reconstructed on pinned Mem0 `01e71093...` (not the exact PR #7103 head); async test timeouts and empty-payload filter behavior remain unresolved.
- **GC diagnostic scope:** The `gc.disable()` intervention proves cyclic GC causes the bimodal tail cliff in *this* CPython 3.12.16 configuration (`[700, 10, 10]`); different GC thresholds or Python runtimes (e.g., 3.13+ incremental GC) will change exact pause timing and frequency.

---

## 8. Reproduction Instructions

```sh
# From repository root (requires pinned Mem0 copies at /tmp/phase2a-mem0-{b,c},
# staged dataset at /tmp/memorybench-1cg, HF snapshot cached offline, and matplotlib):
PY=/tmp/phase2a-venv/bin/python

# 1. Primary matrix (100 sequential subprocess runs x 1,000 calls = 100,000 calls, ~33 min)
$PY experiments/phase2a/run_matrix.py primary --reps 5 --rounds 50 --resume

# 2. Separate GC-callback / GC-disabled diagnostic runs (24 runs x 300 calls, ~4.5 min)
$PY experiments/phase2a/run_matrix.py diagnostics --resume

# 3. Stage-level profiling & scan-depth correlation (~1 min)
$PY experiments/phase2a/run_diagnostics.py

# 4. Statistical summary & monochrome figures
$PY experiments/phase2a/analyze_phase2a.py
MPLCONFIGDIR=/tmp/phase2a-mpl $PY experiments/phase2a/generate_figures.py
```

Raw per-request measurements are preserved under `results/phase2a/raw/` (100 JSON files) and `results/phase2a/diagnostics/` (24 JSON files), with SHA-256 checksums indexed in [environment_manifest.json](../results/phase2a/environment_manifest.json) and aggregated tables in [summary.json](../results/phase2a/summary.json).

---

## 9. Recommended Next Experiment

**Phase 2B — Selectivity Sweep & Python GC Interaction Study (plus upstream PR #7103 update):**
1. Sweep metadata eligibility across `{10%, 1%, 0.1%}` and payload blob sizes `{0 B, 128 B, 1 KB, 4 KB}` to map the exact crossover where lazy materialization transitions from GC-eliminating win to native-FAISS/predicate-scan bound.
2. Compare CPython default GC thresholds against an optional upstream-friendly note showing how Baseline B triggers gen-2 scans with zero cycles collected — strengthening the evidence package for [Mem0 PR #7103](https://github.com/mem0ai/mem0/pull/7103) without modifying production GC settings.
3. Only after completing selectivity characterization, evaluate multi-threaded/concurrent request behavior under Mem0's existing locking model.
