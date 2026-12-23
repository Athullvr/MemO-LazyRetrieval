# Phase 2B: Performance Boundary Characterization of Lazy Materialization in Mem0 FAISS

**Branch:** `research/phase2b-performance-boundaries` (branched from Phase 2A checkpoint `6923280`)  
**Status:** Complete local research checkpoint — not pushed, not merged into `main`  
**Primary measurements:** **70,000 timed requests** across **35 configurations** × 5 independent counterbalanced processes × 200 measured calls/process (1,000 pooled calls per variant/config, after 20 warm-ups/process)  
**Separate probes:** 58 `tracemalloc`, shallow-copy, predicate-call, `OutputData`, and native `faiss.IndexFlatIP.search` probes (29 screening configs × 2 variants)

> **Scope & design note:** Screening across 29 provider configs (Stages A–C) plus 6 `Memory.search` configs (Stage D) used `10` shuffled passes (`200` calls/process × `5` independent processes = `1,000` calls per variant/config) rather than `1,000` calls/process to keep the total matrix runtime practical (~54 minutes combined) while preserving `N = 5` independent paired processes. All results are single-host synthetic CPU observations at `10,000` records. Sequential service rate (`1000 / mean_ms`) is **not** concurrent throughput.

---

## 1. Executive Summary

Lazy result materialization (Variant C) retained substantial latency advantages over the reconstructed PR #7103 full-index baseline (Baseline B) across **every filtered configuration tested** — including the worst-case `0%` match scan, `0.1%` insufficient-match adversarial queries, `100%` nonempty-filter queries, `top_k = 100`, and `64`-key nested payloads. **No filtered crossover point (where B outperforms C) was observed within the tested parameter space.**

- **Stage A (Filter Selectivity, 10k, `top_k=10`, provider):** Paired process-level P50 speedups ranged from **`4.64×`** (`0.1%` adversarial, scanning median `9,836` candidates) and **`4.93×`** (`0%` empty match, scanning all `10,000`) up to **`18.15×`** (`100%` nonempty filter) and **`18.80×`** (`50%` natural); P99 paired speedups ranged from **`9.23×` to `39.75×`**. Only the **unfiltered** control (`filter_mode="none"`) showed no statistically detectable difference in P50 (`0.97×`, 95% CI `[0.87×, 1.09×]`).
- **Stage B (`top_k` Sensitivity, `1 → 100`):** Increasing `top_k` reduced relative speedups as expected (e.g., `10%` natural P50 paired speedup `20.71× → 17.50× → 15.39× → 11.49×` for `k = 1, 10, 50, 100`), while remaining far above `1.0×` even for insufficient-match (`< top_k`) workloads (`0.1%`, `k=50/100` returning `10/10`: `4.70×–4.77×` P50, `10.90×–10.91×` P99).
- **Stage C (Payload Byte Size vs. Top-Level Key Count, shallow `dict.copy()`):** Varying uniform blob bytes from **`0 B → 4,096 B`** (fixed 8 keys) left `tracemalloc` peak **unchanged** (`7.89 MB` B vs. `0.13 MB` C). Varying **top-level key count** from **`4 → 16 → 64` keys** (0 B blob) scaled Baseline B's peak allocation **3× (`7.01 MB → 9.81 MB → 21.01 MB`)** and P50 latency (`37.30 ms* → 45.47 ms → 77.81 ms`), while Variant C stayed nearly flat (`2.49–2.72 ms`, `0.13–0.15 MB`). Adding a `10 KB` nested dict on 64 keys did **not** increase `tracemalloc` peak (`21.01 MB` vs. `21.01 MB`), consistent with shallow copying (`dict.copy()`), though Baseline B's P50 increased `77.81 → 88.80 ms` (possibly Pydantic traversal or GC scanning of nested references; unverified).
- **Stage D (`Memory.search` w/ real CPU MiniLM):** All 6 boundary configurations showed paired P50 speedups of **`2.30×–3.40×`** and P99 speedups of **`7.50×–13.67×`** (`B gc2 = 219–220` vs. `C gc2 = 0` per config).
- **Scan-depth correlation (H3):** Across all 20 filtered Stage A–B configurations, Variant C's P50 latency correlated linearly with median `_apply_filters` calls at **`r = 0.991`**.
- **Correctness (H5):** Across all **70,000 primary calls**, `0` errors, `0` timeouts, `0` oracle failures, `0` payload mismatches, `0` provider score failures, `0` out-of-scope records, and `0` duplicates (`53,800` exact-order, `16,200` tie-equivalent).

*\*Note: `C_keys_4_flat` runs 3–5 experienced a host CPU clock drop (see Section 5), inflating its Baseline B P50 from `22.6–23.9 ms` (r1–r2) to `35.0–42.4 ms` (r3–r5).*

---

## 2. Stage Results

Pooled metrics aggregate all `1,000` calls (`5 × 200`). **Paired speedup estimates and 95% Student-t CIs** (`df = 4`, `t_crit = 2.776`) use the **`N = 5` independent process-level summaries**. Pooled ratios are descriptive only.

### 2.1 Stage A — Filter Selectivity (`10,000` records, `top_k=10`, FAISS provider)

| Config | Eligible | Filter Calls (C med.) | B P50 / P95 / P99 (ms) | C P50 / P95 / P99 (ms) | P50 Pooled Ratio | P50 Paired [95% CI] | P99 Paired [95% CI] | B / C Gen-2 GC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_sel_0pct_k10` | 0 | 10,000 | 33.67 / 86.22 / 94.42 | 6.82 / 8.26 / 9.71 | 4.94× | 4.93× `[4.47, 5.44]` | 9.99× `[7.92, 12.59]` | 420 / 0 |
| `A_sel_0p1pct_nat_k10` | 10 | 8,087 | 32.10 / 84.00 / 85.85 | 6.34 / 8.06 / 9.05 | 5.06× | 5.07× `[4.86, 5.29]` | 9.67× `[8.59, 10.89]` | 420 / 0 |
| `A_sel_0p1pct_adv_k10` | 10 | 9,836 | 30.98 / 82.55 / 85.45 | 6.52 / 8.55 / 9.62 | 4.75× | 4.64× `[4.50, 4.78]` | 9.23× `[8.00, 10.65]` | 420 / 0 |
| `A_sel_1pct_nat_k10` | 100 | 906 | 27.99 / 76.01 / 78.07 | 2.31 / 2.70 / 3.27 | 12.13× | 12.09× `[11.86, 12.33]` | 25.53× `[21.85, 29.83]` | 420 / 0 |
| `A_sel_1pct_adv_k10` | 100 | 4,458 | 28.78 / 76.61 / 80.02 | 3.99 / 5.52 / 5.92 | 7.22× | 7.38× `[6.69, 8.14]` | 13.62× `[12.33, 15.05]` | 420 / 0 |
| `A_sel_10pct_nat_k10` | 1,000 | 96 | 27.99 / 75.87 / 80.64 | 1.59 / 1.97 / 2.53 | 17.63× | 17.50× `[16.08, 19.06]` | 35.21× `[27.21, 45.56]` | 420 / 0 |
| `A_sel_10pct_adv_k10` | 1,000 | 1,136 | 28.13 / 76.25 / 83.01 | 2.46 / 3.95 / 4.38 | 11.43× | 12.04× `[10.76, 13.48]` | 18.62× `[15.99, 21.68]` | 420 / 0 |
| `A_sel_50pct_nat_k10` | 5,000 | 18 | 28.80 / 77.43 / 83.57 | 1.52 / 1.95 / 2.22 | 18.92× | 18.80× `[16.05, 22.01]` | 38.90× `[31.65, 47.81]` | 420 / 0 |
| `A_sel_50pct_adv_k10` | 5,000 | 114 | 29.00 / 78.96 / 88.34 | 1.80 / 2.80 / 3.28 | 16.12× | 16.19× `[15.25, 17.18]` | 27.09× `[23.84, 30.77]` | 420 / 0 |
| `A_sel_100pct_filtered_k10` | 10,000 | 10 | 27.72 / 76.08 / 81.01 | 1.55 / 1.97 / 2.20 | 17.91× | 18.15× `[15.74, 20.94]` | 39.75× `[32.98, 47.92]` | 420 / 0 |
| *Control:* `A_unfiltered_k10` | 10,000 | 0 | 0.39 / 0.69 / 0.84 | 0.41 / 0.72 / 0.94 | 0.96× | 0.97× `[0.87, 1.09]` | 0.89× `[0.80, 0.99]` | 0 / 0 |

*Nonempty 100%-matching filter vs. unfiltered:* Passing `{"user_id": "target"}` when 100% of records match still triggers full-index `fetch_k = 10,000` in both variants. Baseline B spends `27.72 ms` P50 (`81.01 ms` P99, `gc2=420`), whereas unfiltered takes `0.39 ms` P50 (`0.84 ms` P99, `gc2=0`) — a **~71× P50 penalty** purely from post-search eager materialization of discarded results. Note on `A_unfiltered_k10` P99 (`0.89×`, CI `[0.80×, 0.99×]`): a slight `~0.10 ms` upper-tail difference (B `0.84 ms` vs. C `0.94 ms`) was observed on the unfiltered bypass branch, though C and B execute identical code there (`return self._parse_output(...)`); treat this as small-sample noise (`N = 5` pairs, `200` calls/process, no multiplicity correction) rather than an algorithmic penalty.

![Figure 1: Filter Selectivity Sweep](figures/phase2b/fig1_selectivity_sweep.png)

### 2.2 Stage B — `top_k` Sensitivity (`10,000` records, FAISS provider)

| Config | Eligible / Returned | Filter Calls (C med.) | OutputData B / C | B P50 / P99 (ms) | C P50 / P99 (ms) | P50 Paired [95% CI] | P99 Paired [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B_sel_0p1pct_nat_k1` | 10 / 1 | 784 | 10,000 / 1 | 27.65 / 76.91 | 2.22 / 4.71 | 12.30× `[12.03, 12.59]` | 18.67× `[12.72, 27.41]` |
| `B_sel_0p1pct_nat_k50` *(insuff.)* | 10 / 10 | 10,000 | 10,000 / 10 | 28.78 / 79.53 | 6.15 / 7.32 | 4.70× `[4.41, 5.02]` | 10.90× `[10.29, 11.55]` |
| `B_sel_0p1pct_nat_k100` *(insuff.)* | 10 / 10 | 10,000 | 10,000 / 10 | 28.95 / 81.43 | 6.21 / 7.34 | 4.77× `[4.27, 5.34]` | 10.91× `[9.91, 12.02]` |
| `B_sel_0p1pct_adv_k100` *(insuff.)* | 10 / 10 | 10,000 | 10,000 / 10 | 32.90 / 90.96 | 6.18 / 11.57 | 4.75× `[4.34, 5.19]` | 9.56× `[7.00, 13.07]` |
| `B_sel_10pct_nat_k1` | 1,000 / 1 | 6 | 10,000 / 1 | 27.10 / 76.01 | 1.32 / 1.65 | 20.71× `[19.31, 22.22]` | 45.79× `[43.05, 48.70]` |
| `B_sel_10pct_nat_k50` | 1,000 / 50 | 495 | 10,000 / 50 | 32.88 / 83.60 | 1.96 / 2.40 | 15.39× `[13.38, 17.71]` | 34.12× `[31.62, 36.83]` |
| `B_sel_10pct_nat_k100` | 1,000 / 100 | 994 | 10,000 / 100 | 28.49 / 81.85 | 2.43 / 2.90 | 11.49× `[10.53, 12.54]` | 27.37× `[23.38, 32.04]` |
| `B_sel_100pct_nat_k1` | 10,000 / 1 | 1 | 10,000 / 1 | 26.52 / 74.17 | 1.33 / 1.74 | 19.73× `[19.03, 20.45]` | 42.83× `[40.10, 45.75]` |
| `B_sel_100pct_nat_k50` | 10,000 / 50 | 50 | 10,000 / 50 | 27.70 / 82.98 | 1.55 / 1.85 | 18.04× `[15.74, 20.67]` | 42.95× `[36.14, 51.05]` |
| `B_sel_100pct_nat_k100` | 10,000 / 100 | 100 | 10,000 / 100 | 26.61 / 74.25 | 1.70 / 1.96 | 15.59× `[15.21, 15.99]` | 37.85× `[37.04, 38.69]` |

*(Corresponding `k=10` rows appear in Stage A above.)*

![Figure 2: Top-k Sensitivity](figures/phase2b/fig2_topk_sensitivity.png)

### 2.3 Stage C — Payload Byte Size vs. Top-Level Key Count (`10k`, `10%` natural, `top_k=10`)

| Config | Top-Level Keys | Blob / Nested Bytes | B Peak `tracemalloc` | C Peak `tracemalloc` | B P50 / P99 (ms) | C P50 / P99 (ms) | P50 Paired [95% CI] |
|---|---:|---|---:|---:|---:|---:|---:|
| `C_bytes_0_keys8` | 8 | 0 B / — | 7.89 MB | 0.13 MB | 27.16 / 87.10 | 1.51 / 1.87 | 18.38× `[16.72, 20.20]` |
| `C_bytes_128_keys8` | 8 | 128 B / — | 7.89 MB | 0.13 MB | 33.81 / 91.24 | 1.66 / 2.42 | 18.30× `[16.15, 20.73]` |
| `C_bytes_1024_keys8` | 8 | 1,024 B / — | 7.89 MB | 0.13 MB | 30.65 / 91.31 | 1.71 / 2.40 | 17.80× `[16.00, 19.80]` |
| `C_bytes_4096_keys8` | 8 | 4,096 B / — | 7.89 MB | 0.13 MB | 30.45 / 93.18 | 1.70 / 2.45 | 17.95× `[16.68, 19.32]` |
| `C_keys_4_flat`* | 4 | 0 B / — | 7.01 MB | 0.13 MB | 37.30* / 102.94* | 2.49* / 3.47* | 14.35× `[13.41, 15.36]` |
| `C_keys_16_flat` | 16 | 0 B / — | 9.81 MB | 0.13 MB | 45.47 / 115.46 | 2.66 / 4.02 | 17.14× `[17.02, 17.25]` |
| `C_keys_64_flat` | 64 | 0 B / — | 21.01 MB | 0.15 MB | 77.81 / 142.08 | 2.72 / 3.56 | 28.74× `[27.91, 29.60]` |
| `C_keys_64_nested10k` | 64 | 0 B / 10 KB nested | 21.01 MB | 0.15 MB | 88.80 / 180.49 | 2.76 / 3.94 | 32.52× `[30.68, 34.47]` |

All Stage C configurations executed `payload_copies = 10,000` / `OutputData = 10,000` (B) vs. `10` / `10` (C) and `apply_filter_calls = 96` (median). The identical `tracemalloc` peaks across `0 B → 4,096 B` (`7.89 MB`) and between `C_keys_64_flat` and `C_keys_64_nested10k` (`21.01 MB`) directly reflect shallow `dict.copy()` semantics: copying a dict duplicates the hash table of top-level keys/pointers, **not** string blobs or nested sub-dicts.

![Figure 3: Payload Byte Size vs. Top-Level Key Count](figures/phase2b/fig3_payload_sensitivity.png)

### 2.4 Stage D — Boundary Validation via `Memory.search` (Real CPU MiniLM, `10k`)

| Config | Returned Range | B P50 / P95 / P99 (ms) | C P50 / P95 / P99 (ms) | P50 Paired [95% CI] | P99 Paired [95% CI] | B / C Gen-2 GC |
|---|---|---:|---:|---:|---:|---:|
| `D_mem0_0pct_k10` | `[0, 0]` | 63.25 / 277.98 / 301.69 | 27.27 / 33.19 / 40.03 | 2.30× `[2.18, 2.42]` | 7.50× `[5.81, 9.69]` | 220 / 0 |
| `D_mem0_0p1pct_adv_k100`† | `[6, 10]` | 63.48 / 283.53 / 305.13 | 27.59 / 34.22 / 41.63 | 2.30× `[2.18, 2.43]` | 8.20× `[6.23, 10.79]` | 220 / 0 |
| `D_mem0_10pct_nat_k10` | `[10, 10]` | 60.36 / 273.27 / 289.62 | 17.83 / 19.58 / 21.84 | 3.40× `[3.33, 3.47]` | 13.67× `[12.03, 15.54]` | 220 / 0 |
| `D_mem0_10pct_adv_k10` | `[10, 10]` | 61.83 / 279.28 / 299.80 | 19.95 / 23.53 / 30.24 | 3.12× `[2.96, 3.28]` | 10.80× `[8.38, 13.91]` | 219 / 0 |
| `D_mem0_100pct_filtered_k10` | `[10, 10]` | 58.48 / 270.58 / 290.23 | 17.07 / 22.58 / 30.48 | 3.39× `[3.22, 3.58]` | 11.74× `[8.48, 16.27]` | 220 / 0 |
| `D_mem0_100pct_filtered_k100` | `[100, 100]` | 60.46 / 276.09 / 306.09 | 19.42 / 21.80 / 25.66 | 3.15× `[3.00, 3.30]` | 12.07× `[9.44, 15.45]` | 220 / 0 |

†*Threshold behavior observed during Stage D:* Mem0's `Memory.search` enforces `0 <= threshold <= 1` (default `0.1`). Called with `threshold=0.0`, it filters out 1–4 of the 10 eligible adversarial records that carry negative cosine similarities (`min = -0.136`), yielding returned counts in `[6, 10]`. The `mem0-real` oracle applies the same `sims >= 0.0` filter (`provider` remains unfiltered on score).

![Figure 4: Stage D — Memory.search Boundary Validation](figures/phase2b/fig4_stage_d_mem0_boundaries.png)

![Figure 5: Allocation Peak (tracemalloc) and Candidate Scan-Depth Scaling](figures/phase2b/fig5_allocation_and_scan_depth.png)

---

## 3. Hypotheses Evaluation

| Hypothesis | Verdict | Evidence Summary |
|---|---|---|
| **H1:** Lazy materialization retains meaningful latency advantages across filter selectivity | **Strongly supported** | Across `0% → 100%` nonempty filters, P50 paired speedups span `4.64×–18.80×` (provider) and `2.30×–3.40×` (`Memory.search`); P99 speedups span `9.23×–39.75×` (provider) and `7.50×–13.67×` (`Memory.search`). No filtered crossover point was observed. |
| **H2:** Increasing `top_k` reduces the relative materialization advantage | **Supported** | At `10%` natural, P50 paired speedup declines monotonically from `20.71×` (`k=1`) to `11.49×` (`k=100`); at `100%`, from `19.73×` to `15.59×`; at `0.1%`, from `12.30×` (`k=1`) to `4.70×–4.77×` (`k=50/100`, capped at 10 eligible matches). |
| **H3:** Candidate scan depth explains a substantial portion of remaining lazy latency | **Strongly supported** | Across all 20 filtered Stage A–B configs, median `_apply_filters` calls explain Variant C P50 latency linearly (`r = 0.991`, ranging from `1.32 ms` at `1–6` calls to `6.82 ms` at `10,000` calls). |
| **H4:** Payload size influences allocation overhead via shallow-copy semantics and structure | **Supported** | `tracemalloc` peak stayed constant across `0–4,096 B` blobs (`7.89 MB`) and when adding a `10 KB` nested dict (`21.01 MB`), while scaling `3×` from `4 → 64` top-level keys (`7.01 → 21.01 MB`). |
| **H5:** Correctness preserved across sparse, dense, and insufficient-match workloads | **Supported within tested scope** | `0/70,000` errors, timeouts, oracle failures, payload mismatches, score failures, out-of-scope records, or duplicates across `0%`, `0.1%` (`< top_k`), `1%`, `10%`, `50%`, and `100%`. |

---

## 4. Correctness Notes & Transparency

- **1-ULP float32 tie tolerance (`1e-6`):** On `A_sel_50pct_nat_k10`, query 9 contains three duplicate synthetic records tied at cosine `0.52813959`, with a `1.192e-7` (1-ULP float32) rounding difference between BLAS and FAISS exceeding Phase 2A's `1e-7` tolerance (`set diff = 0`, identical 10 IDs). `experiments/phase2b/run_boundary.py` uses `tie_tol=1e-6` (Phase 2A files remain untouched).
- **Returned counts:** Confirmed `[0, 0]` on `0%`, `[10, 10]` on `0.1%` provider `k=50/100`, `[6, 10]` on `0.1%` adversarial `Memory.search` (`threshold=0.0`), `[1, 1]` on `k=1`, `[50, 50]` on `k=50`, and `[100, 100]` on `k=100`.

---

## 5. Limitations

- **Host CPU clock-rate drift (`C_keys_4_flat`):** Telemetry recorded `cpu_mhz_mean` dropping from `~2.08–2.28 GHz` (runs 1–2: B P50 `22.6–23.9 ms`, C P50 `1.63–1.65 ms`) to `~0.95–1.92 GHz` (runs 3–5: B P50 `35.0–42.4 ms`, C P50 `2.57–2.68 ms`), carrying into subsequent Stage C runs and inflating absolute latencies on `C_keys_4_flat` relative to `C_bytes_0_keys8`. Paired B/C ratios remain valid within each run because B and C ran back-to-back counterbalanced.
- **Reduced calls/process (`200` vs. `1,000`):** Chosen to complete 35 configs × 5 independent processes in practical time; per-process P99 is estimated from 200 calls (2nd-largest observation), producing slightly wider intervals than Phase 2A.
- **`N = 5` pairs (`df = 4`), no multiplicity correction:** Paired Student-t CIs assume approximate normality of log-ratios and should be read as descriptive uncertainty bounds.
- **Single host, 10k records, sequential only:** No concurrent throughput, lock contention, mutation workload, or 100k-record scaling is tested. Native `faiss.IndexFlatIP.search` remains exhaustive (`~2.4–3.2 ms` in probe runs).
- **Unexplained nested-dict latency increment:** `C_keys_64_nested10k` raised Baseline B P50 from `77.81` to `88.80 ms` despite identical `tracemalloc` peak (`21.01 MB`); Pydantic v2 nested-dict validation or GC reference traversal are plausible hypotheses not isolated here.

---

## 6. Artifact Storage & Reproduction

All 350 raw JSON files (`results/phase2b/raw_screening/` and `results/phase2b/raw_stage_d/`) are archived losslessly as deterministic `gzip-9` (`.json.gz`, `mtime=0`) with both `uncompressed_sha256` and `compressed_sha256` recorded in [environment_manifest.json](../results/phase2b/environment_manifest.json).

```sh
PY=/tmp/phase2a-venv/bin/python

# 1. Verify archived .json.gz integrity
$PY -c "
import gzip, hashlib, json
from pathlib import Path
man = json.loads(Path('results/phase2b/environment_manifest.json').read_text())
for e in man['raw_files']:
    gz = Path(e['path']).read_bytes()
    assert hashlib.sha256(gz).hexdigest() == e['compressed_sha256']
    assert hashlib.sha256(gzip.decompress(gz)).hexdigest() == e['uncompressed_sha256']
print('Verified', len(man['raw_files']), 'Phase 2B archives')
"

# 2. Recompute summary & regenerate monochrome figures directly from .json.gz
$PY experiments/phase2b/analyze_phase2b.py
MPLCONFIGDIR=/tmp/phase2a-mpl $PY experiments/phase2b/generate_phase2b_figures.py
```

---

## 7. Recommended Next Step

Phase 2A and Phase 2B together provide strong, reproducible evidence for an upstream follow-up contribution on Mem0 PR #7103 (covering selectivity `0%–100%`, `top_k = 1–100`, insufficient-match safety, shallow-copy key-count scaling, and zero-collected gen-2 GC amplification). Next logical engineering phases (if pursued) are either: (a) isolating the `64_nested10k` Pydantic validation overhead with a targeted micro-benchmark, or (b) evaluating concurrent multi-threaded retrieval and read/write lock contention under Mem0's locking model.
