# Methodology and evidence index

Phase 1C-G v2 compared B, a reconstruction of the PR #7103 full-index provider change on pinned Mem0 `01e71093f862b7a76d83384433f7be3a955da06e`, with C, B plus lazy result materialization. Full-index FAISS search and existing metadata predicates remain in both. The exact PR head is different from the pinned base; the exact PR head is `dfd4f2123525ef6ef62844ef16539914c96673fe`.

The generator produces 10,000 synthetic texts (the first 1,000 form the smaller corpus), 20 fixed queries, and a seeded 10% eligible cohort; a second cohort is chosen for low similarity to stress late candidates. all-MiniLM-L6-v2 revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` supplies normalized 384-dimensional CPU vectors. Each configuration has three processes, 20 warmups and 100 timed calls per process. B/C order is counterbalanced. The provider timer excludes query-vector conversion and output extraction; the real `Memory.search` timer includes local query embedding and formatting. Index construction, model load and serialization are outside the timer. P99 is descriptive, based on only three processes. Sequential service rate in historical reports is the reciprocal of mean per-call time, not concurrent throughput.

A filtered NumPy exact-vector oracle checks result IDs, scores, scope and duplicates. Equal-score boundary ties are allowed against the oracle; paired B/C comparisons reported no order or score differences. The 4,200 calls per variant include 3,600 filtered and 600 unfiltered calls. Separate probes instrument allocations and object construction; `tracemalloc` excludes native buffers and cannot measure total process memory.

| Claim or artifact | Evidence |
|---|---|
| Protocol, full tables, caveats | [v2 summary](../results/phase1c/1cg2-summary.json) and this document |
| Environment, source hashes, 84 raw-file hashes | [v2 environment manifest](../results/phase1c/1cg2-environment.json) |
| Pooled metrics and paired differences | [v2 summary](../results/phase1c/1cg2-summary.json); [raw runs](../results/phase1c/) named `1cg2-*` |
| Harness and aggregation | [workload](../experiments/phase1c/1cg_realistic.py), [summary script](../experiments/phase1c/1cg_summarize.py) |
| Allocation counts and traced peak | [probe](../experiments/phase1c/1cg_allocations.py), [baseline 10k natural](../results/phase1c/1cg-allocation-10000-natural-b.json), [lazy 10k natural](../results/phase1c/1cg-allocation-10000-natural-c.json) |
| Provider variants | [baseline patch](../experiments/phase1c/pr7103-provider.patch), [lazy patch](../experiments/phase1c/1cf-lazy-materialization.patch) |
| Frozen/randomized checks | [baseline](../results/phase1c/1cg-correctness-b.json), [lazy](../results/phase1c/1cg-correctness-c.json), [focused test output B](../results/phase1c/1cg-focused-tests-b.txt), [C](../results/phase1c/1cg-focused-tests-c.txt) |
| Revised upstream test | [behavior patch](../experiments/phase1c/1ch2-behavior-test.patch), [three additional tests](../experiments/phase1c/1ch2_behavior_tests.py), [upstream status](UPSTREAM_CONTRIBUTION.md) |
| Original dataset provenance | [v1 provenance](../results/phase1c/1cg-provenance.json); generated corpus and embeddings are not tracked |

Consult [upstream status](UPSTREAM_CONTRIBUTION.md) for subsequent testing and communication. Original measurements have not been rewritten.
