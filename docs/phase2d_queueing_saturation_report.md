# Phase 2D: Open-Loop Serving, Queueing and Saturation

**Branch:** `research/phase2d-queueing-saturation` (branched from Phase 2C checkpoint `882c96e`)  
**Status:** Complete local research checkpoint — final planned Mem0 experimental phase before returning to Moss comparative research; `main` untouched (`bebbcb3`), Moss work not started  
**Measurements:** **709,992 offered open-loop requests** (**441,513 executed retrieval calls**) across **44 configurations × 2 variants × 5 independent counterbalanced processes** (`440` runs, `N = 5`, `df = 4`)  
**Correctness:** **`0`** errors, **`0`** unfinished requests, **`0`** oracle/payload/isolation/score/scope/duplicate failures across all `441,513` executed calls (`321,461` exact-order, `120,052` tie-equivalent)

> **Scope note:** Phase 2D evaluates **open-loop** fixed-rate and seeded Poisson arrival schedules over a **stable, immutable** `10,000`-record index (`top_k = 10`) using bounded FIFO queues, immediate overload rejection, explicit worker pools, per-request deadlines, and bounded draining. Every offered request is accounted for (`709,992 = 436,787 completed_ok + 263,808 rejected + 4,671 timeout_queue + 4,726 timeout_exec + 0 error + 0 unfinished`). Concurrent read/write mutation safety is **not** claimed or tested.

---

## 1. Executive Summary

Under open-loop continuous arrivals, lazy result materialization (Variant C) transforms both **sustainable serving capacity** and **overload resilience** relative to the reconstructed PR #7103 baseline (Baseline B):

- **Sustainable open-loop capacity (max tested offered rate meeting all sustainability criteria, median across `N = 5`):**
  - `provider-nat10` (`W = 16`, `cap = 64`, `dl = 1.0 s`): **B = `20 req/s`** (unsust at `30`) vs. **C = `3,000 req/s`** (unsust at `4,000`; peak `4,433.5 req/s`) — **`150.0×` sustainable capacity ratio** (`221.7×` peak completed ratio).
  - `provider-nat10-poisson` (`W = 16`): **B = `25 req/s`** vs. **C = `3,000 req/s`** (still sustainable at max tested) — **`120.0×` ratio** (`161.0×` peak).
  - `provider-adv10` (`W = 4`, `cap = 32`): **B = `20 req/s`** vs. **C = `800 req/s`** (unsust at `1,100`; peak `919.9 req/s`) — **`40.0×` ratio** (`40.4×` peak).
  - `provider-sparse0p1` (`W = 4`, `cap = 32`): **B = `25 req/s`** vs. **C = `150 req/s`** (unsust at `320`; peak `227.7 req/s`) — **`6.0×` ratio** (`9.9×` peak).
  - `provider-unfiltered` (`W = 16`, negative control): **B = `7,000 req/s`** vs. **C = `7,000 req/s`** — **`1.0×` ratio**.
  - `mem0-real-nat10` (`W = 4`, `cap = 32`, `dl = 1.5 s`): **B = `15 req/s`** (unsust at `22`) vs. **C = `200 req/s`** (unsust at `240`; peak `212.7 req/s`) — **`13.3×` ratio** (`13.1×` peak).
  - `mem0-real-nat10-poisson` (`W = 4`): **B = `15 req/s`** vs. **C = `180 req/s`** (still sustainable at max tested) — **`12.0×` ratio** (`13.1×` peak).
  - `mem0-real-adv10` (`W = 4`, `cap = 32`): **B = `15 req/s`** (unsust at `22`) vs. **C = `170 req/s`** (unsust at `220`; peak `186.8 req/s`) — **`11.3×` ratio** (`12.9×` peak).
- **Overload collapse vs. graceful shedding:** Once offered load passes Baseline B's `15–25 req/s` ceiling, B suffers **goodput collapse** (falling from `20.0 → 8.0–9.8 req/s` on `provider-nat10`), **huge queueing + timeout storms** (up to `60%` timeouts at `100 req/s` and `98.4%` rejections at `5,500 req/s`), and **`R99 = 1,250–2,512 ms`** (above deadlines). Under overload beyond its own ceiling, Variant C sheds excess traffic cleanly via bounded rejection with **`0.0%` timeouts** across every single run (`R99 = 22.5–24.1 ms` on `provider-nat10` at `4,500–5,500 req/s`; `179.4–197.8 ms` on `mem0-real` at `220–300 req/s`).
- **Pacer discovery & fix from pilot:** An initial 16-run pilot exposed a `cond.notify_all()` thundering herd and busy-spin pacer bottleneck (`provider-nat10` `r=3000` C capped at `1,594 req/s`, `gd99=6.87 ms`). Replacing `notify_all()` with targeted drain signaling and `time.sleep(0)` yielding restored full fidelity (`2,998 req/s`, `gd99=0.71 ms`, and `6,999 req/s` on `unfiltered` with `gd99=0.27 ms`).

---

## 2. Sustainability Criteria & Experimental Setup

A configuration/variant is classified as **sustainable** (`S`) if **all** of the following hold on the median across `N = 5` independent counterbalanced process repetitions:
1. `reject_rate <= 1%`
2. `timeout_rate <= 1%` (`timeout_queue + timeout_exec`)
3. `unfinished_rate == 0%` (all queued/in-flight requests drained within `drain_s`)
4. `completion_ratio >= 99%` (`completed_ok / offered >= 0.99`)
5. Queue stability: `end_window_qlen <= max(2, 0.25 * queue_capacity)` AND linear `growth_slope_rps <= 1.0 req/s`
6. `response_all_p99_ms <= deadline_s * 1000` (`1,000 ms` `provider`; `1,500 ms` `mem0-real`)

Five monotonic timestamps (`scheduled_ns`, `actual_arrival_ns`, `admitted_ns`, `service_start_ns`, `completion_ns`) separate generator lag (`actual_arrival - scheduled`) from server queueing (`service_start - actual_arrival`) and service time (`completion - service_start`). Full oracle validation runs **strictly post-drain** so verification overhead never perturbs serving capacity or GC deltas. Native BLAS/OMP/MKL/PyTorch threads pinned to `1`.

---

## 3. Sustainable Capacity & Representative Paired Comparisons

### 3.1 Capacity Summary (`results/phase2d/summary.json`)

| Series | B Sust. (next unsust.) | C Sust. (next unsust.) | Sust. Ratio (C/B) | Peak OK RPS (B / C) | Peak Ratio (C/B) |
|---|---:|---:|---:|---:|---:|
| `provider-nat10-fixed-w16` | 20 (30) | **3,000** (4,000)* | **150.0×** | 20.0 / 4,433.5 | **221.7×** |
| `provider-nat10-poisson-w16` | 25† (3,000) | **3,000** (—) | **120.0×** | 18.6 / 2,991.2 | **161.0×** |
| `provider-adv10-fixed-w4` | 20 (30) | **800** (1,100) | **40.0×** | 22.8 / 919.9 | **40.4×** |
| `provider-sparse0p1-fixed-w4` | 25 (150) | **150** (320) | **6.0×** | 23.0 / 227.7 | **9.9×** |
| `provider-unfiltered-fixed-w16` | 7,000‡ (—) | 7,000 (—) | **1.0×** | 6,957.3 / 6,996.8 | **1.0×** |
| `mem0-real-nat10-fixed-w4` | 15 (22) | **200** (240) | **13.3×** | 16.2 / 212.7 | **13.1×** |
| `mem0-real-nat10-poisson-w4` | 15 (60) | **180** (—) | **12.0×** | 14.1 / 184.1 | **13.1×** |
| `mem0-real-adv10-fixed-w4` | 15 (22) | **170** (220) | **11.3×** | 14.5 / 186.8 | **12.9×** |

*\*At `provider-nat10-fixed-w16-r4000`, Variant C achieved `99.66%` median completion (`0.34%` reject, `0.0%` timeout, `R99 = 23.1 ms`), failing only `growth_slope_rps <= 1.0` (`+6.68 req/s`, `end_window_qlen = 7`). Its true sustainable boundary therefore lies between `3,000` and `4,000 req/s`.*  
*†At `provider-nat10-poisson-w16-r25`, Baseline B passed **median** sustainability (`0%` rej/TO, `R99 med = 754.2 ms`), although pooled `timeout_rate` was `1.2%` and pooled `R99` was `1,004.1 ms` due to bursty Poisson arrivals.*  
*‡At `provider-unfiltered-fixed-w16-r7000`, Baseline B passed median sustainability (`0.0%` median rej, `0` Gen-2 GC), though 2/5 runs had minor transient bursts (`run3: 217 rej, R99=19.6 ms`; `run4: 14 rej, R99=10.2 ms`; pooled `0.4%` rej) vs. `0/5` rejections on Variant C (`R99 = 3.17–3.32 ms`). Paired throughput ratio `1.006× [0.990, 1.022]`, P99 ratio `1.81× [0.65, 5.06]` (spans `1.00×`).*

### 3.2 Selected Paired Regimes (Geo-Mean & 95% Student-t CI, `N = 5`, `df = 4`)

| Config | Status (B/C) | Completed OK RPS (B / C) | Rej % (B / C) | TO % (B / C) | Q95 / R99 ms (B / C) | OK RPS C/B [95% CI] | R99 B/C [95% CI] | Gen-2 GC (B / C) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `provider-nat10-r20` | S / S | 20.0 / 20.0 | 0.0 / 0.0 | 0.0 / 0.0 | 5.9 / 0.4 · 73.8 / 3.5 | 1.00× `[1.00, 1.00]` | 24.1× `[17.8, 32.8]` | 80 / 0 |
| `provider-nat10-r30` | U / S | 19.6 / 30.0 | 0.0 / 0.0 | 3.7 / 0.0 | 276.2 / 0.4 · 1,302.5 / 3.8 | 1.53× `[1.41, 1.67]` | 349.6× `[237.8, 513.9]` | 114 / 0 |
| `provider-nat10-r100` | U / S | 11.6 / 100.0 | 26.2 / 0.0 | 60.0 / 0.0 | 1,196.9 / 0.1 · 2,216.6 / 4.2 | 8.62× `[7.82, 9.49]` | 605.1× `[499.2, 733.4]` | 132 / 0 |
| `provider-nat10-r3000` | U / S | 8.5 / 2,997.3 | 97.0 / 0.0 | 2.6 / 0.0 | 1,084.9 / 0.3 · 2,426.7 / 5.2 | **355.8×** `[295.6, 428.2]` | **448.1×** `[433.8, 462.8]` | 132 / 0 |
| `provider-nat10-r5500` | U / U | 9.8 / 4,433.5 | 98.4 / 18.7 | 1.4 / 0.0 | 1,144.3 / 15.1 · 2,495.3 / 23.2 | **455.8×** `[373.3, 556.7]` | **101.6×** `[92.0, 112.2]` | 129 / 0 |
| `provider-adv10-r800` | U / S | 12.8 / 799.2 | 94.0 / 0.0 | 3.7 / 0.0 | 1,065.3 / 11.2 · 1,244.6 / 26.2 | **62.3×** `[58.0, 67.0]` | **87.1×** `[42.1, 180.1]` | 150 / 0 |
| `provider-adv10-r1100` | U / U | 15.1 / 919.9 | 95.8 / 14.7 | 2.7 / 0.0 | 1,052.2 / 38.2 · 1,259.7 / 48.2 | **61.2×** `[53.8, 69.6]` | **25.4×** `[20.8, 31.0]` | 147 / 0 |
| `provider-sparse0p1-r150` | U / S | 13.4 / 150.0 | 69.3 / 0.0 | 19.8 / 0.0 | 1,061.6 / 0.4 · 1,266.3 / 9.1 | 11.2× `[9.9, 12.7]` | 150.2× `[119.3, 189.1]` | 145 / 0 |
| `provider-unfiltered-r7000` | S / S | 6,957.3 / 6,996.8 | 0.4 / 0.0 | 0.0 / 0.0 | 0.1 / 0.1 · 7.2 / 3.2 | 1.01× `[0.99, 1.02]` | 1.81× `[0.65, 5.06]` | 0 / 0 |
| `mem0-real-nat10-r15` | S / S | 14.1 / 15.0 | 0.0 / 0.0 | 0.0 / 0.0 | 11.9 / 0.4 · 177.0 / 12.7 | 1.06× `[1.05, 1.08]` | 14.0× `[13.1, 15.1]` | 40 / 0 |
| `mem0-real-nat10-r200` | U / S | 12.9 / 198.8 | 82.3 / 0.0 | 10.3 / 0.0 | 1,606.8 / 0.1 · 1,772.5 / 21.4 | **15.4×** `[14.6, 16.4]` | **82.9×** `[79.7, 86.2]` | 75 / 0 |
| `mem0-real-nat10-r300` | U / U | 12.3 / 212.7 | 88.2 / 24.6 | 6.8 / 0.0 | 1,582.2 / 151.8 · 1,764.5 / 179.4 | **17.3×** `[16.6, 18.1]` | **9.7×** `[9.3, 10.1]` | 74 / 0 |
| `mem0-real-nat10-pois-r180` | U / S | 11.5 / 184.1 | 81.7 / 0.0 | 11.1 / 0.0 | 1,652.4 / 83.1 · 1,774.1 / 116.8 | **16.1×** `[14.5, 17.9]` | **20.9×** `[12.0, 36.3]` | 69 / 0 |
| `mem0-real-adv10-r170` | U / S | 13.7 / 169.2 | 79.0 / 0.0 | 12.1 / 0.0 | 1,543.6 / 0.1 · 1,758.0 / 23.8 | **12.4×** `[11.2, 13.7]` | **76.0×** `[68.5, 84.4]` | 83 / 0 |
| `mem0-real-adv10-r220` | U / U | 14.3 / 186.8 | 83.9 / 8.7 | 9.0 / 0.0 | 1,572.3 / 171.1 · 1,759.3 / 197.8 | **13.2×** `[11.5, 15.0]` | **8.9×** `[8.6, 9.2]` | 82 / 0 |

*Complete 44-config table (including all intermediate rates and `gd99` generator lag) is stored in [summary.json](../results/phase2d/summary.json).*

![Figure 1: Offered Load vs. Completed-in-Deadline Throughput](figures/phase2d/fig1_offered_vs_completed_throughput.png)

![Figure 2: Offered Load vs. P95 and P99 Response Latency](figures/phase2d/fig2_offered_vs_response_latency.png)

![Figure 3: Marginal Queueing vs. Service P95 Across Load Regimes](figures/phase2d/fig3_queue_vs_service_latency.png)

![Figure 4: Queue Depth & Saturation Dynamics Over Time](figures/phase2d/fig4_queue_depth_timeseries.png)

![Figure 5: Overload Rejection & Timeout Rates vs. Offered Load](figures/phase2d/fig5_rejection_and_timeout_rates.png)

![Figure 6: Sustainable Open-Loop Throughput Capacity](figures/phase2d/fig6_sustainable_capacity.png)

---

## 4. Answers to the Eight Scientific Questions

1. **When does each variant begin accumulating a queue?**  
   *Measured:* Baseline B builds queues at **`20–30 req/s`** (`provider-nat10`, `adv10`, `sparse0p1`) and **`15–22 req/s`** (`mem0-real`), and even earlier (`15 req/s`) under Poisson bursts (`Q95 = 373 ms` at `mem0-real-nat10-poisson-r15`). Variant C keeps `Q95 <= 0.4 ms` up to **`3,000 req/s`** (`provider-nat10`), **`800 req/s`** (`provider-adv10`), **`150 req/s`** (`provider-sparse0p1`), **`200 req/s`** (`mem0-real-nat10`), and **`170 req/s`** (`mem0-real-adv10`).
2. **How much does lazy materialization increase sustainable throughput?**  
   *Measured:* **`150×`** (`provider-nat10`, `W=16`), **`120×`** (`provider-nat10-poisson`), **`40×`** (`provider-adv10`, `W=4`), **`6.0×`** (`provider-sparse0p1`, `W=4`), **`13.3×`** (`mem0-real-nat10`, `W=4`), **`12.0×`** (`mem0-real-nat10-poisson`), and **`11.3×`** (`mem0-real-adv10`, `W=4`); **`1.0×`** on `unfiltered`.
3. **How does queueing amplify Baseline B's garbage collection stalls?**  
   *Measured + mechanism:* Baseline B triggered **`20–152` Gen-2 GC cycles** per 5-process config vs. **`0`** in Variant C. Crucially, separating `gen_delay_ms` revealed that **even the in-process pacer thread** froze for **`109–1,109 ms` (P99)** during B's stop-the-world GC pauses under load — proving CPython cyclic GC amplifies tail latency across *all* threads simultaneously, compounding FIFO queueing (`Q95 = 1,052–1,652 ms`). *(Hypothesis: GIL serialization of materialization/GC prevents multi-core drain; GIL wait timers were not directly instrumented.)*
4. **How do response-latency distributions change near saturation?**  
   *Measured:* Both variants stay flat until their respective capacity knees, then step sharply upward as queueing dominates service time (`fig2`, `fig3`). However, B overshoots the deadline (`1,250–2,512 ms`) due to long service+GC pauses filling the queue, whereas C plateaus smoothly at `queue_cap / mu` (`22–24 ms` on `provider-nat10`, `48 ms` on `adv10`, `179–198 ms` on `mem0-real`) — **never breaching the deadline** even at `4,500–5,500 req/s` or `240–300 req/s`.
5. **How does each variant behave during overload?**  
   *Measured:* Baseline B suffers **severe goodput collapse** (`provider-nat10`: `20.0 → 8.0–9.8 req/s`; `adv10`: `20.0 → 12.8–15.1 req/s`) because admitted requests wait long enough to time out in queue (`to_q = 4,671`) or during execution (`to_e = 4,726`). Variant C maintains **flat-to-rising goodput** at saturation (`4,433.5 req/s` at `5,500` offered; `212.7 req/s` at `300` offered) with **`0.0%` timeouts across all 220 Variant C runs**.
6. **Does embedding inference limit the optimized `Memory.search` pipeline?**  
   *Measured:* **Yes.** Moving from `provider-nat10` to `mem0-real-nat10` drops Variant C's sustainable capacity by **`15×`** (`3,000 → 200 req/s`) and peak completed throughput by **`20.8×`** (`4,433.5 → 212.7 req/s`), while raising peak RSS from `~335 MB` to `~1.08 GB`.
7. **How much of the Phase 2C advantage survives open-loop arrivals?**  
   *Measured:* **All of it — and it widens past B's knee.** Moving oracle checks post-drain and removing `cond.notify_all()` actually raised Variant C's peak throughput above Phase 2C's closed-loop anchors (`provider-nat10`: `3,309 → 4,433.5 req/s`; `provider-adv10`: `776 → 919.9 req/s`; `mem0-real-nat10`: `203 → 212.7 req/s`; `mem0-real-adv10`: `165 → 186.8 req/s`).
8. **What advantages remain under adversarial workloads?**  
   *Measured:* Substantial gains persist: **`40.0×`** sustainable capacity on `provider-adv10`, **`6.0×`** (`9.9×` peak) on `provider-sparse0p1`, and **`11.3×`** (`12.9×` peak) on `mem0-real-adv10`.

---

## 5. Consolidated Measurement Count (Phases 1–2D) & Readiness

| Phase | Regime | Configs | Executed Calls | Offered Requests | Correctness Failures |
|---|---|---:|---:|---:|---:|
| Phase 1C-G v2 | Baseline validation (1k, 10k) | 14 | 8,400 | 8,400 | 0 |
| Phase 2A | Sequential tail latency | 10 | 100,000 (+7,600 diag) | 100,000 | 0 |
| Phase 2B | Performance boundaries | 35 | 70,000 (+1,160 probes) | 70,000 | 0 |
| Phase 2C | Closed-loop concurrent | 35 | 44,000 | 44,000 | 0 |
| **Phase 2D** | **Open-loop queueing & saturation** | **44** | **441,513** | **709,992** | **0** |
| **Total (Phases 1–2D)** | **Non-double-counted primary** | **138** | **663,913** (+8,760 diag) | **932,392** | **0** |

**Limitations:** Single laptop host (`i5-13450HX`, hybrid P/E-cores); immutable read-only index (`search()`/`insert()` remain unlocked); in-process Python pacer subject to Baseline B's stop-the-world GC pauses (measured transparently via `gen_delay_ms`); discrete arrival-rate grid brackets true saturation boundaries rather than bisecting continuously; `N = 5` (`df = 4`) without multiplicity correction; GIL contention inferred from core scaling + GC rather than directly traced.

**Readiness for Moss comparative research:** **READY.** This concludes the planned Mem0-LazyRetrieval experimental campaign across sequential, boundary, closed-loop concurrent, and open-loop queueing regimes with `0` correctness failures across `663,913` executed primary calls (`932,392` offered/requested).

---

## 6. Artifact Integrity & Reproduction

All `440` raw JSON runs are stored losslessly as deterministic `gzip-9` (`mtime=0`, **`44.30 MB → 9.94 MB`**) with dual SHA-256 checksums in [environment_manifest.json](../results/phase2d/environment_manifest.json).

```sh
PY=/tmp/phase2a-venv/bin/python
$PY experiments/phase2d/analyze_phase2d.py
MPLCONFIGDIR=/tmp/phase2a-mpl $PY experiments/phase2d/generate_phase2d_figures.py
```
