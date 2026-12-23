# Limitations

- Single CPU host, fixed thread configuration, synthetic dataset and 20 repeated queries; no independently adjudicated semantic relevance or production traces.
- Full-index candidate search and native FAISS arrays remain; the prototype optimizes Python materialization, not asymptotic index search. Python-traced allocation is not total RSS or native memory.
- Pooled latency quantiles and reciprocal mean service rate do not establish concurrent throughput, statistical significance, or stable tail latency. Large baseline tails have no established cause.
- `Memory.search` includes local embedding inference but not a complete agent, hosted service, application network, or hybrid keyword/entity path.
- The inherited filter passes empty payloads in some cases; no general tenant isolation guarantee is established. Concurrent mutation is untested.
- The unchanged lazy variant fails an upstream test that mocks a private helper; the revised test exercises public behavior. The final reported 40/40 output was not independently preserved. Async search and metadata update timed out and remain unresolved.
- The baseline is reconstructed from the PR provider change on the pinned commit, not the exact PR checkout or a released Mem0 build. Model and generated data availability, paths, missing test patches/logs and package provenance constrain reproduction; see [reproducibility](REPRODUCIBILITY.md).
- Original project materials that Athul V.R. owns and is authorized to license are released under Apache-2.0; Mem0-derived patches, upstream PR contributions, dependencies, and model metadata remain subject to their respective licenses and attribution notices (see [third-party notices](THIRD_PARTY_NOTICES.md)). No formal legal opinion is represented.
