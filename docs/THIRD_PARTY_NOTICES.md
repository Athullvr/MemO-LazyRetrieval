# Third-party notices

## Mem0

The provider and behavior patches include context derived from [Mem0](https://github.com/mem0ai/mem0), pinned at commit `01e71093f862b7a76d83384433f7be3a955da06e`. The pinned upstream [LICENSE](https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/LICENSE) is Apache License 2.0 and its copyright appendix identifies **Copyright 2023 Taranjeet Singh**. The full license text, including that upstream copyright notice, is retained in [LICENSE](../LICENSE). Neither the pinned provider file nor the corresponding upstream test file has a separate copyright header, and the pinned repository has no root NOTICE file. Other upstream components may carry their own notices.

`pr7103-provider.patch` reconstructs the filtered full-index correction discussed in [PR #7103](https://github.com/mem0ai/mem0/pull/7103); [PR #7067](https://github.com/mem0ai/mem0/pull/7067) independently proposes the same correction. Their contributors retain credit. `1cf-lazy-materialization.patch` is the experimental follow-up, and `1ch2-behavior-test.patch` modifies the upstream test. The patch diffs mark modified lines. No upstream acceptance of this follow-up is claimed.

## Model, dependencies and data

The pinned [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md) identifies Apache-2.0. Its model weights are not distributed here. FAISS, NumPy, PyTorch, Sentence Transformers, Qdrant and other dependencies are not bundled; their licenses and any binary-distribution notices apply when obtaining or redistributing them separately. The included generated benchmark fixture and results derive from the experiment's synthetic generator; no external corpus or user data was found in the content audit.

The author (Athul V.R.) has approved Apache-2.0 for original project materials they own and are authorized to license. That approval does not grant rights in third-party content or change its terms. Excluded Moss-related materials, private backups, and artifacts outside this clean release remain in a separate local private archive. This notice documents provenance and attribution; it is not formal legal advice.
