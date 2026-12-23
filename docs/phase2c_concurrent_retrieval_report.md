# Phase 2C: Concurrent Retrieval and Async Compatibility

**Branch:** `research/phase2c-concurrent-retrieval` (branched from Phase 2B checkpoint `36aa47f`)  
**Status:** Complete local research checkpoint — `main` untouched (`bebbcb3`), Phase 2D and Moss work not started  
**Primary measurements:** **44,000 closed-loop concurrent requests** (`32,000` FAISS provider + `12,000` `Memory.search` w/ shared CPU MiniLM) across **35 configurations** × **5 independent counterbalanced processes** (`N = 5`, `df = 4`)  
**Compatibility tests:** 9 bounded pytest suites + 3 16-way `AsyncMemory.search()` tests across Original (`d3ea8cf2...`), Baseline B (`5fd5b519...`), and Lazy C (`fad20340...`)

> **Scope note:** Phase 2C uses **closed-loop** `ThreadPoolExecutor` concurrency (`C = 1, 2, 4, 8, 16`) over a **stable, immutable** `10,000`-record index (`top_k = 10`). Concurrent throughput (`completed_requests / wall_elapsed_s`) is strictly distinct from earlier sequential service rates. Open-loop arrival rates, queueing, overload, and backpressure are reserved for Phase 2D. Concurrent read/write mutation is **not** guaranteed or tested.

---

## 1. Executive Summary

Lazy result materialization (Variant C) delivers dramatically larger advantages under **multi-threaded CPython concurrency** than in sequential runs — unlocking multi-core scaling inside native GIL-releasing `faiss.IndexFlatIP.search`, whereas Baseline B remains almost completely GIL-serialized and degrades under thread contention:

- **Best-case concurrent gain (`provider-nat10`, `C = 16` threads):**
  - Throughput: **`3,309.4 req/s` (C)** vs. **`20.7 req/s` (B)** — paired geometric mean **`159.99×`** (95% CI `[150.26×, 170.36×]`).
  - P50 latency: **`3.2 ms` (C)** vs. **`582.2 ms` (B)** — **`184.81×`** `[167.50×, 203.90×]`.
  - P99 latency: **`9.1 ms` (C)** vs. **`1,729.6 ms` (B)** — **`180.70×`** `[143.36×, 227.76×]`.
  - CPU cores utilized: **`7.62`** (C) vs. **`1.06`** (B); Gen-2 GC: **`0`** (C) vs. **`281`** (B).
- **End-to-end `Memory.search` w/ shared CPU MiniLM (`C = 4` peak / `C = 16`):**
  - `nat10`: `C = 4` peaks at **`203.0 req/s`** vs. `17.0 req/s` (**`11.94×`**, `[10.68×, 13.33×]`), P99 `26.8` vs. `443.1 ms` (**`14.87×`**); `C = 16` delivers `176.2` vs. `16.5 req/s` (**`10.68×`**), `3.34` vs. `1.24` cores.
  - Worst-case filtered `sparse0p1` (`0.1%` adversarial): `C = 1` **`4.17×`** throughput / **`2.25×`** P50 / **`10.00×`** P99; `C = 4` **`6.14×`** throughput (`101.6` vs. `16.6 req/s`) / **`6.85×`** P99; `C = 16` **`6.15×`** throughput / **`6.51×`** P99 (`214.8` vs. `1,434.7 ms`).
- **Baseline B actually regresses under concurrency:** On `provider-nat10`, Baseline B throughput *drops* from `23.7` (`C=1`) → `20.7 req/s` (`C=16`, `-13%`) while its P99 balloons `74.6 → 1,729.6 ms` (`23×` worse), driven by GIL contention (`1.06` cores) and stop-the-world Gen-2 GC scans (`267–335` provider, `82–86` `mem0-real`).
- **Concurrent correctness & isolation:** Across **all `44,000` concurrent requests**: **`0` errors, `0` timeouts, `0` deadlocks, `0` oracle failures, `0` payload failures, `0` object-identity isolation failures** (`item.payload is not store.docstore[rid]`), **`0` score failures, `0` out-of-scope results, and `0` duplicates** (`32,784` exact-order, `11,216` tie-equivalent).
- **Async compatibility resolved:** In the clean isolated venv (`/tmp/phase2a-venv`), **zero timeouts** occurred across Original, B, and C. All `21/21` non-langchain async/metadata tests (including `TestPreserveCustomMetadata::test_async_update_preserves_custom_metadata`) passed in `< 1.0 s`, and 16-way concurrent `AsyncMemory.search()` on real FAISS (with matching records strictly beyond `internal_limit = 60`) returned identical oracle-matching results in `8.5 ms` (C) vs. `15.3 ms` (B) vs. `13.0 ms` (orig).

---

## 2. Async Compatibility Investigation & Thread-Safety Inspection

Complete stdout/stderr logs are preserved in `results/phase2c/async_compat/` (12 logs + `summary.json`).

| Variant | `tests/test_memory.py -k "async or metadata"` | `tests/test_memory.py -k search` | `tests/vector_stores/test_faiss.py` | 16-way `AsyncMemory.search()` (real FAISS) |
|---|---|---|---|---|
| **Original (`d3ea8cf2...`)** | 21 passed, 3 failed* (0.96s, **no timeout**) | 5/5 passed (0.61s) | 35/35 passed (0.88s) | PASS (`5/5` oracle match, `13.0 ms`) |
| **Baseline B (`5fd5b519...`)** | 21 passed, 3 failed* (0.87s, **no timeout**) | 5/5 passed (0.60s) | 34/35 passed† (0.86s) | PASS (`5/5` oracle match, `15.3 ms`) |
| **Lazy C (`fad20340...`)** | 21 passed, 3 failed* (0.85s, **no timeout**) | 5/5 passed (0.59s) | 34/35 passed‡ (0.86s) | PASS (`5/5` oracle match, `8.5 ms`) |

*\*All 3 failures across Original, B, and C are identical optional-dependency failures: `test_async_procedural_memory_{langchain_strips_code_blocks,langchain_list_content,empty_content_raises}` fail fast with `langchain-core is required to pass a custom LLM to procedural memory`.*  
*†Expected without PR test diff: `test_search_with_filters_overfetch_not_truncated` expects old mock lacking `ntotal`.*  
*‡Known test-compatibility mismatch: `test_search_with_filters` mocks private `_parse_output()`, bypassed by lazy filtering.*

**Root cause of historical Phase 1C-H3 timeout:** Under a clean single virtualenv with `pytest`, `pytest-asyncio`, and `pytest-mock` co-installed (no mixed `PYTHONPATH` across two venvs), `TestPreserveCustomMetadata::test_async_update_preserves_custom_metadata` passed immediately on all three variants. The historical timeout was therefore **not** induced by Baseline B or Lazy C (nor reproduced in clean pinned Mem0 `01e71093...`); it appears specific to the earlier mixed Phase 1C-H3 test environment.

**Locking boundary in `mem0/vector_stores/faiss.py`:** `delete()` and `update()` are decorated with `@_locked` (`self._lock = threading.RLock()`), whereas **`search()` and `insert()` are NOT locked**. Consequently:
- Read-only concurrent `search()` over an immutable index has zero lock contention and was race-free across all 44,000 requests.
- **Concurrent read/write (`search()` + `update()`/`delete()`/`insert()`) is NOT synchronized** by `self._lock` and is **not** claimed safe.

---

## 3. Concurrent Performance Results (`44,000` Measured Requests)

`provider`: `160` closed-loop requests/process × `5` paired processes (`800` requests per variant/config, `32,000` total).  
`mem0-real`: `80` closed-loop requests/process × `5` paired processes (`400` requests per variant/config, `12,000` total).  
All CIs are paired log-ratio Student-t (`N = 5` process pairs, `df = 4`, `t_crit = 2.776`). Native BLAS/OMP/MKL/PyTorch threads pinned to `1`.

### 3.1 Representative Concurrent Throughput & Latency Table (`C = 1, 2, 4, 8, 16`)

| Mode / Workload | C | B RPS / P50 / P99 (ms) | C RPS / P50 / P99 (ms) | B / C Cores | C/B RPS [95% CI] | B/C P99 [95% CI] | B / C Gen-2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `provider-nat10` | 1 | 23.7 / 25.4 / 74.6 | 623.4 / 1.5 / 2.5 | 0.99 / 1.00 | 26.34× `[24.40, 28.43]` | 31.75× `[28.39, 35.51]` | 335 / 0 |
| `provider-nat10` | 2 | 23.8 / 87.3 / 110.3 | 1,176.7 / 1.5 / 2.8 | 1.03 / 1.95 | 49.43× `[46.89, 52.09]` | 39.16× `[33.09, 46.34]` | 335 / 0 |
| `provider-nat10` | 4 | 22.0 / 158.9 / 320.9 | 2,040.9 / 1.6 / 4.5 | 1.04 / 3.58 | 92.42× `[84.32, 101.31]` | 80.16× `[66.71, 96.31]` | 335 / 0 |
| `provider-nat10` | 8 | 21.0 / 307.8 / 847.9 | 2,613.0 / 1.8 / 5.4 | 1.04 / 5.71 | 123.98× `[106.05, 144.93]` | 142.62× `[127.35, 159.73]` | 329 / 0 |
| `provider-nat10` | 16 | 20.7 / 582.2 / 1,729.6 | **3,309.4** / 3.2 / 9.1 | 1.06 / **7.62** | **159.99×** `[150.26, 170.36]` | **180.70×** `[143.36, 227.76]` | 281 / 0 |
| `provider-adv10` | 1 | 23.8 / 25.6 / 72.0 | 374.9 / 2.4 / 4.2 | 1.00 / 1.00 | 15.74× `[15.31, 16.17]` | 17.34× `[16.54, 18.18]` | 335 / 0 |
| `provider-adv10` | 4 | 22.6 / 146.7 / 328.1 | 775.6 / 4.1 / 10.4 | 1.04 / 2.22 | 34.31× `[32.38, 36.35]` | 30.02× `[22.79, 39.53]` | 335 / 0 |
| `provider-adv10` | 16 | 20.4 / 582.7 / 1,702.6 | 743.5 / 11.1 / 60.7 | 1.06 / 2.48 | 36.35× `[32.12, 41.15]` | 29.92× `[24.82, 36.06]` | 285 / 0 |
| `provider-sparse0p1` | 1 | 21.5 / 29.4 / 79.9 | 152.6 / 6.7 / 8.4 | 1.00 / 1.00 | 7.08× `[6.44, 7.78]` | 9.83× `[8.84, 10.92]` | 335 / 0 |
| `provider-sparse0p1` | 4 | 22.8 / 155.6 / 346.4 | 220.8 / 14.8 / 59.6 | 1.04 / 1.34 | 9.61× `[8.64, 10.69]` | 7.56× `[4.82, 11.88]` | 335 / 0 |
| `provider-sparse0p1` | 8 | 23.9 / 285.1 / 669.6 | 263.3 / 18.5 / 118.2 | 1.05 / 1.36 | 11.01× `[10.80, 11.23]` | 5.62× `[4.35, 7.26]` | 329 / 0 |
| `provider-sparse0p1` | 16 | 22.8 / 526.3 / 1,731.9 | 248.4 / 34.8 / 252.4 | 1.06 / 1.39 | 10.89× `[10.37, 11.44]` | 6.77× `[5.54, 8.27]` | 267 / 0 |
| `provider-unfiltered` | 1 | 1,808.1 / 0.4 / 1.2 | 1,940.9 / 0.4 / 1.1 | 1.00 / 1.00 | 1.07× `[0.92, 1.24]` | 1.12× `[0.87, 1.43]` | 0 / 0 |
| `provider-unfiltered` | 4 | 4,888.6 / 0.5 / 2.6 | 4,520.5 / 0.4 / 3.5 | 3.34 / 3.37 | 0.92× `[0.79, 1.07]` | 0.74× `[0.57, 0.97]`* | 0 / 0 |
| `provider-unfiltered` | 16 | 4,733.2 / 1.8 / 6.8 | 4,920.4 / 1.6 / 6.6 | 5.67 / 5.41 | 1.04× `[0.81, 1.33]` | 1.01× `[0.84, 1.21]` | 0 / 0 |
| `mem0-real-nat10` | 1 | 15.7 / 34.0 / 183.0 | 93.8 / 10.5 / 12.4 | 1.00 / 0.99 | 5.97× `[5.58, 6.39]` | 14.81× `[12.95, 16.92]` | 85 / 0 |
| `mem0-real-nat10` | 4 | 17.0 / 252.2 / 443.1 | **203.0** / 19.3 / 26.8 | 1.13 / 2.45 | **11.94×** `[10.68, 13.33]` | **14.87×** `[10.83, 20.43]` | 85 / 0 |
| `mem0-real-nat10` | 16 | 16.5 / 894.6 / 1,384.5 | 176.2 / 88.2 / 112.0 | 1.24 / 3.34 | 10.68× `[9.57, 11.92]` | 12.87× `[11.29, 14.68]` | 84 / 0 |
| `mem0-real-adv10` | 1 | 15.5 / 34.8 / 183.1 | 83.5 / 11.8 / 14.8 | 1.00 / 0.99 | 5.38× `[4.90, 5.92]` | 12.87× `[11.55, 14.35]` | 85 / 0 |
| `mem0-real-adv10` | 4 | 16.9 / 252.3 / 449.6 | 165.0 / 23.0 / 38.0 | 1.13 / 2.20 | 9.76× `[8.55, 11.15]` | 11.29× `[7.20, 17.69]` | 85 / 0 |
| `mem0-real-adv10` | 16 | 16.4 / 913.1 / 1,377.0 | 148.1 / 103.6 / 141.8 | 1.24 / 2.92 | 9.03× `[8.04, 10.16]` | 9.94× `[8.67, 11.39]` | 82 / 0 |
| `mem0-real-sparse0p1` | 1 | 15.3 / 35.0 / 188.2 | 63.8 / 15.5 / 20.3 | 1.00 / 0.99 | 4.17× `[3.88, 4.49]` | 10.00× `[7.89, 12.67]` | 85 / 0 |
| `mem0-real-sparse0p1` | 4 | 16.6 / 257.2 / 442.5 | 101.6 / 38.3 / 59.7 | 1.13 / 1.83 | 6.14× `[5.66, 6.65]` | 6.85× `[5.22, 9.00]` | 85 / 0 |
| `mem0-real-sparse0p1` | 16 | 15.9 / 953.7 / 1,434.7 | 98.0 / 159.3 / 214.8 | 1.23 / 2.31 | 6.15× `[5.70, 6.64]` | 6.51× `[5.61, 7.54]` | 85 / 0 |

*Complete 35-config table (including `C = 2, 8` for all workloads) is stored in [summary.json](../results/phase2c/summary.json).*  
*\*Note on `provider-unfiltered-c4` P99 (`0.74× [0.57, 0.97]`): both variants execute the identical bypass branch (`return self._parse_output(...)`); this `~0.9 ms` tail blip (`2.6 vs. 3.5 ms`) reflects small-sample (`N=5`, `160` reqs/process) noise with no multiplicity correction across 140 CIs (`C=1,2,8,16` all span `1.00×`).*

![Figure 1: Concurrent Throughput vs. Concurrency](figures/phase2c/fig1_throughput_vs_concurrency.png)

![Figure 2: P50 and P99 Request Latency vs. Concurrency](figures/phase2c/fig2_latency_vs_concurrency.png)

![Figure 3: Variant C vs. Baseline B Throughput Improvement](figures/phase2c/fig3_throughput_ratio.png)

![Figure 4: Python Gen-2 GC Under Concurrency](figures/phase2c/fig4_gc_concurrency.png)

![Figure 5: Correctness, Isolation, and Error Counts](figures/phase2c/fig5_correctness_and_errors.png)

---

## 4. Answers to the Seven Scientific Questions

1. **Does lazy materialization retain its performance advantage under concurrency?**  
   *Observed:* **Yes — and the relative gap widens dramatically** (up to **`159.99×`** throughput and **`180.70×`** P99 on `provider-nat10` at `C=16`, and **`11.94×`** throughput on `mem0-real-nat10` at `C=4`).
2. **Does reducing Python allocations improve concurrent throughput?**  
   *Observed + proposed explanation:* **Yes.** Skipping 9,990 discarded `OutputData` + `dict.copy()` allocations keeps Variant C mostly inside native GIL-releasing `faiss.IndexFlatIP.search` (`7.62` cores utilized on `provider-nat10` `C=16`, `5.3×` throughput scaling vs. `C=1`). Baseline B stays pinned at `1.04–1.06` cores (provider) and `1.23–1.24` cores (`mem0-real`) and loses throughput from `C=1 → C=16`. *(Note: GIL release is a proposed mechanism consistent with `cpu_cores_utilized` jumping `1.06 → 7.62`, not directly traced via GIL wait timers.)*
3. **Does garbage collection amplify latency across simultaneous requests?**  
   *Observed:* **Yes.** Baseline B triggered `267–335` gen-2 collections (provider) and `82–86` (`mem0-real`) per 5-process config vs. **`0`** in Variant C. Because CPython cyclic GC pauses **all** Python threads during collection, concurrent `P99` in Baseline B exploded from `74.6 ms` (`C=1`) to **`1,729.6 ms`** (`C=16`, provider) and `183.0 → 1,434.7 ms` (`mem0-real`).
4. **Does either variant encounter thread-safety or async compatibility problems?**  
   *Observed:* **Zero** thread-safety, deadlock, timeout, isolation, or oracle failures across `44,000` read-only concurrent calls and 16-way `AsyncMemory.search()`. The historical Phase 1C-H3 async timeout did not reproduce in our clean single virtualenv. **Boundary:** `search()` and `insert()` are **not** protected by `self._lock`; concurrent mutations remain unsupported and unverified.
5. **At what concurrency level do performance gains begin to diminish?**  
   *Observed:*
   - `provider-nat10`: Still scaling up to `C=16` (`3,309 req/s`), though scaling efficiency falls `0.94 (C=2) → 0.82 (C=4) → 0.52 (C=8) → 0.33 (C=16)`.
   - `provider-adv10` & `provider-sparse0p1`: Throughput saturates near **`C=4–8`** (`2.2–2.5` cores and `1.34–1.39` cores), capped by Python predicate-loop time holding the GIL.
   - `mem0-real` (all 3 workloads): Throughput peaks at **`C=4`** (`203.0 / 165.0 / 101.6 req/s`) and slightly dips/plateaus at `C=8–16` (`176.2 / 148.1 / 98.0 req/s`).
6. **Does embedding inference become the dominant bottleneck?**  
   *Observed:* **Yes for Variant C.** At `C=4`, `provider-nat10` sustains `2,040.9 req/s` vs. `mem0-real-nat10` `203.0 req/s` (**10× lower** throughput ceiling), and `Memory.search` peak RSS increases from `331 MB` to `~1.09 GB`. For Baseline B, Python materialization + GC (`15–17 req/s`) still dominates even embedding inference (`1.24` cores vs. C's `3.34`).
7. **Are there measurable regressions in unfiltered retrieval?**  
   *Observed:* **No statistically detectable regression** in throughput or P50 across `C = 1, 2, 4, 8, 16` (`C/B` throughput ratios `0.92×–1.07×`, all 95% CIs span `1.00×`). One unfiltered P99 cell (`C=4`: `0.74× [0.57, 0.97]`) fell slightly below `1.00` on identical code paths — consistent with small-sample tail noise without multiplicity correction.

---

## 5. Limitations & Phase 2D Readiness

- **Closed-loop only:** Measures steady-state saturation throughput and concurrent latency with fixed in-flight workers `C`, **not** open-loop Poisson arrivals, queueing delay, timeout shedding, or backpressure (reserved for **Phase 2D**).
- **Immutable read-only index:** Concurrent mutations (`insert`/`update`/`delete` interleaved with `search`) remain unsafe/unsupported because `search()` and `insert()` do not acquire `self._lock`.
- **Single host (`16` logical CPUs, hybrid P/E-core laptop):** `i5-13450HX` mixes P-cores and E-cores, explaining why CPU scaling softens beyond `C=4–8` under closed-loop contention. Thermal drift and unadjusted multiplicity across 140 CIs (`N = 5`, `df = 4`) apply.
- **Unfiltered `mem0-real` unavailable:** Mem0's `Memory.search` requires at least one scope filter (`user_id`, `agent_id`, or `run_id`).
- **Peak RSS & memory:** Stable across concurrency: `~331 MB` (`provider`), `~1.07–1.13 GB` (`mem0-real`).
- **Readiness for Phase 2D:** **READY.** Phase 2C cleanly characterizes closed-loop concurrency ceilings (`C=4` for `mem0-real` `~100–200 req/s`, `C=4–8` for `adv10`/`sparse0p1`, `C=16` `~3,309 req/s` for `provider-nat10`), giving exact capacity anchors for open-loop arrival-rate and queueing experiments.

---

## 6. Reproduction & Artifact Integrity

All `350` raw JSON files (`results/phase2c/raw_provider/` + `raw_mem0_real/`) are stored losslessly as deterministic `gzip-9` (`.json.gz`, `mtime=0`, **1.22 MB → 0.55 MB**) with dual SHA-256 checksums in [environment_manifest.json](../results/phase2c/environment_manifest.json).

```sh
PY=/tmp/phase2a-venv/bin/python
$PY experiments/phase2c/analyze_phase2c.py
MPLCONFIGDIR=/tmp/phase2a-mpl $PY experiments/phase2c/generate_phase2c_figures.py
```
