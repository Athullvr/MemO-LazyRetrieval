# Lazy Materialization for Filtered FAISS Retrieval in Mem0

This independent systems-engineering study examines the cost of constructing results during filtered FAISS retrieval in Mem0. It preserves a prototype, tests, and measurements from a synthetic CPU workload. It is not an official Mem0 project or a claim of production performance.

## Motivation and approach

Mem0 [issue #6998](https://github.com/mem0ai/mem0/issues/6998) describes a recall problem: fetching only `2 * top_k` nearest neighbors before applying a metadata filter can miss eligible records farther down the ranking. [PR #7103](https://github.com/mem0ai/mem0/pull/7103) by xu-jia-ming and [PR #7067](https://github.com/mem0ai/mem0/pull/7067) by rajatnagda45 propose full-index candidate retrieval to address that problem. Credit for the recall correction belongs to those contributors.

This study evaluates a complementary optimization on top of that correction: inspect each ranked candidate's existing metadata first, and copy its payload and construct an output object only when the filter accepts it. It retains the full-index FAISS search and existing filter semantics. It does not itself provide the recall fix.

```mermaid
flowchart LR
  subgraph B[Baseline: reconstructed PR correction]
    B1[Full-index FAISS search] --> B2[Copy and construct all candidate outputs]
    B2 --> B3[Apply metadata filter and take top k]
  end
  subgraph C[Lazy materialization]
    C1[Full-index FAISS search] --> C2[Inspect ranked candidate metadata]
    C2 --> C3[Filter; copy and construct accepted outputs]
    C3 --> C4[Stop after top k accepted]
  end
```

The baseline is the PR #7103 **provider correction reconstructed on pinned Mem0 commit** `01e71093f862b7a76d83384433f7be3a955da06e`. It is neither an exact checkout of the PR nor a released Mem0 version. The lazy variant adds the [experimental patch](experiments/phase1c/1cf-lazy-materialization.patch).

## Primary results

Phase 1C-G v2 used synthetic text, 10% eligible records, top-10 retrieval, one CPU host, and local all-MiniLM embeddings. Each cell below is the median of 300 timed calls across three processes. Ratios use unrounded medians.

| Workload | Baseline P50 | Lazy P50 | Speedup |
|---|---:|---:|---:|
| FAISS provider, 1k natural | 1.578 ms | 0.141 ms | 11.22x |
| FAISS provider, 10k natural | 25.586 ms | 1.571 ms | 16.29x |
| FAISS provider, 10k adversarial | 25.817 ms | 2.406 ms | 10.73x |
| Memory.search, real embeddings, 1k natural | 10.782 ms | 9.012 ms | 1.20x |
| Memory.search, real embeddings, 10k natural | 34.868 ms | 10.884 ms | 3.20x |
| Memory.search, real embeddings, 10k adversarial | 35.315 ms | 12.247 ms | 2.88x |

Provider timing excludes embedding inference; `Memory.search` includes local CPU query inference and formatting. The [verification](PUBLICATION_READINESS.md#evidence-and-validation) records the underlying medians and historical rounding differences. The unfiltered provider control measured baseline/lazy P50 of 0.0530/0.0537 ms at 1k and 0.6583/0.6762 ms at 10k. These are local observations, not a concurrent throughput measurement.

In a separate 10k natural allocation probe, result-object constructions fell from 10,000 to 10 and the traced Python allocation peak fell from 7,880,957 to 129,261 bytes, approximately 98.36%. This is not a measurement of total process memory or FAISS native allocations. See [methodology and evidence](docs/METHODOLOGY.md).

## Correctness and testing

Across 4,200 timed retrieval calls per variant, the recorded oracle checks passed and no paired result-order or score differences were observed. Boundary-score ties were treated as equivalent against the independent filtered NumPy oracle; this does not establish semantic relevance.

The contribution package reports 40/40 revised focused tests per variant: 37 upstream-module tests, including a real-index behavioral replacement, plus three additional tests. The final 40/40 console output was not independently preserved. The unchanged lazy variant had one failure in a test that mocks the private `_parse_output` helper; the replacement tests public behavior. Async and metadata test timeouts remain unresolved, and comprehensive upstream compatibility is not established. See [upstream status](docs/UPSTREAM_CONTRIBUTION.md).

## Method and reproduction

Each configuration used three processes, 20 warmups per process, and 100 timed calls over 20 repeated queries; variant order was counterbalanced. The natural cohort was seeded; the adversarial cohort deliberately placed eligible records late in the ranking. Construction and model load were excluded from retrieval timings. The study used a single Linux CPU host, Python 3.12.16, and one thread each for OMP, OpenBLAS, and MKL. The [methodology](docs/METHODOLOGY.md) links the measurements and explains timing boundaries.

Reproduction requires a prepared pinned Mem0 source tree, the baseline and lazy patches, recorded dependency versions, and a separately obtained cached model. Corpus and embedding files were generated in `/tmp` and are not committed. No complete benchmark environment lock is available in this release. Follow [reproduction instructions](docs/REPRODUCIBILITY.md); turnkey or bitwise reproduction has not been demonstrated.

## Repository navigation

- [Methodology and evidence index](docs/METHODOLOGY.md): claims, scripts, raw results, and manifests.
- [Reproducibility](docs/REPRODUCIBILITY.md): source, environment, commands, hashes, and gaps.
- [Limitations](docs/LIMITATIONS.md) and [upstream contribution status](docs/UPSTREAM_CONTRIBUTION.md).
- [Experiments](experiments/phase1c/) and [preserved results](results/phase1c/): patches, test scripts, fixtures, and raw observations.
- [Publication readiness](PUBLICATION_READINESS.md): outstanding licensing, safety, and release decisions.

The complete earlier investigation and original Git history are preserved separately in a private local archive.

## Technical report

*Optimizing Filtered Retrieval in Mem0: An Experimental Study of Lazy Result Materialization in FAISS*, by Athul V.R., is being prepared. Its intended location is `docs/technical-report.pdf`; the PDF is not yet available.

## Limitations

The measurements cover a single host, synthetic records, one embedding model, and 1k/10k index sizes. They do not establish production performance, semantic retrieval quality, concurrent throughput, general thread safety, or async compatibility. FAISS still searches the full index and allocates its native result arrays. The inherited empty-payload filter behavior also prevents a general isolation claim. See [limitations](docs/LIMITATIONS.md).

## Upstream contribution status

An initial discussion comment has been posted on PR #7103. No separate upstream PR has been submitted, and no acceptance or merge of this optimization is claimed. The prototype and its revised tests remain subject to human and upstream review.

## Citation, licensing, and AI assistance

Use [CITATION.cff](CITATION.cff) to cite the software and its research title. Apache-2.0 is proposed for eligible original code pending the author’s approval and ownership confirmation; no original-project license is granted by this draft. Mem0-derived patches are subject to upstream Apache-2.0 terms and applicable notices; dependencies and model artifacts have their own terms. See [third-party notices](docs/THIRD_PARTY_NOTICES.md).

Codex AI assistance was used for portions of the experimental code, tests, benchmark tooling, and documentation. Human review and independent verification remain necessary.
