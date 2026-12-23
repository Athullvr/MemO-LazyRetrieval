# Publication readiness

## Assessment

**CONDITIONAL GO** for author review of this local release candidate; **NO-GO for public distribution** until the author approves the proposed original-code license and confirms ownership, third-party and dataset rights are reviewed, and the exact public tree and Git history are approved. No remote publication, repository rename or visibility change was performed.

## Evidence and validation

Phase 1C-G v2 used 3 processes per configuration, 20 warmups and 100 timed calls per process. The 84 raw files contain 4,200 calls per variant (8,400 total). Recorded summary checks show no paired order or score differences. Filtered and unfiltered calls were checked against the exact-vector oracle, which permits exact-score boundary ties. The 10k natural object probe records 10,000 versus 10 constructions and Python-traced peak of 7,880,957 versus 129,261 bytes (98.36% reduction), not total process memory.

The six README table medians are consistent with pooled raw measurements. Three older report values differ by 0.001 ms: 2.407, 10.885 and 12.248 ms, versus raw pooled medians 2.406496, 10.8844745 and 12.2474935 ms; the README uses conventional three-decimal rounding. No raw benchmark artifact or validated provider patch was changed.

The original manifest lists hashes for 84 v2 raw files; verify them and the summary before release. Original and clean lazy-patch SHA-256 is `aea9ddaf9d4bb21b47c016fc244f4f1b19c32dc0afca69f7aad9b1c759ace4fe`. The baseline and lazy patches passed applicability checks against local corresponding pinned sources; the behavior-test patch passed a reverse check against a copy where it was already applied. These are patch integrity checks, not a new benchmark or independent test run. Git whitespace checking flags blank context lines in the preserved patch files; those spaces are part of unified-diff syntax and were retained to preserve patch bytes and applicability.

The 40/40 revised test count per variant is reported, but the final console output was not independently preserved. The unchanged lazy variant failed a test that mocks a private helper. Async search and metadata timeouts are unresolved; comprehensive upstream compatibility and upstream acceptance are not claimed.

## Private preservation

A complete archive of the original repository, including its `.git`, working tree and ignored files, was created under `publication-work/private-backup/original-repository.tar` relative to the original repository. It was compared against the source using `tar --compare` and a SHA-256 checksum was recorded alongside it. This archive includes local credentials and must remain private. The generated `/tmp/memorybench-1cg` corpus and embeddings were copied into that private backup and verified against their recorded SHA-256 values. Cached model weights and other separate system directories were not archived; the original repository itself was not deleted or rewritten. Preserve the backup outside any eventual public repository.

## Rights and safety

`LICENSE.proposed` is Apache-2.0 license text only; applying it to eligible original code requires the author's approval and ownership confirmation. No root `LICENSE` has been activated. Upstream Mem0-derived patches remain subject to upstream Apache-2.0 terms and applicable notices; see [third-party notices](docs/THIRD_PARTY_NOTICES.md). Review dependency and model licenses, copyright notices, PR contributions, synthetic dataset ownership and any bundled notices. No legal clearance is claimed.

The release candidate excludes earlier proprietary or uncleared comparison materials. A Mem0 environment manifest retains one historical `moss_cloud_calls: 0` metadata field; the raw file is preserved without modification. Review the manifest and remaining raw files for local paths and private information. The candidate tree has no matches for the limited private-key, common token and credential-assignment patterns checked, and no `/home/` paths were detected; the fresh local commits contain only the candidate files. Pattern-based scans are not proof that files or history are safe. The full original Git history must remain private until separately reviewed.

## Reproduction constraints

The baseline is the PR #7103 provider change reconstructed on pinned Mem0 commit `01e71093f862b7a76d83384433f7be3a955da06e`, not the exact PR checkout or a released build. Python and dependency versions are recorded, but a complete portable lockfile is absent. The script requires fixed temporary paths and a separately obtained model. Corpus and embeddings are private and can be regenerated in a clean environment subject to the fixed-path and manifest safeguards in [reproducibility](docs/REPRODUCIBILITY.md). The PR test update and final full console output are missing. No benchmark or model download was run during release preparation; bitwise and independent reproduction are not established.

## Proposed GitHub migration after explicit approval

1. Review the complete candidate tree, raw manifests, local paths, secret scan, citations, notices and proposed license. Confirm the remote repository identity, ownership, visibility, and whether any existing collaborators or links must be retained. The original local `origin` is configured as `https://github.com/Athullvr/MemO-Moss.git`; the requested MemO-LazyRetrieval name must be verified on GitHub before any action.
2. Copy the private backup to secure, access-controlled storage and verify its SHA-256 after transfer. Consider a separate **private archival repository** containing the original Git history and a secure backup of working files; Git alone will not archive ignored files or credentials safely. Confirm the archive is private and complete before considering any changes to the existing remote.
3. After owner approval, choose a migration method: rename the existing GitHub repository to a private archival name and create a **new** repository named `MemO-LazyRetrieval`, or create the clean repository under a different available name and retain the original unchanged. Renaming affects existing URLs and may interact with redirects; check GitHub's current behavior and ownership rules before acting. Never force-push the clean history over the existing repository.
4. In the clean local candidate, after approval, rename `LICENSE.proposed` to `LICENSE`, update references and any approved ownership notice, review the generated commit, then create an approved local commit for those changes. Confirm no unrelated remote is configured using `git remote -v`.
5. Create the new repository with the agreed visibility and no auto-generated initial files. Set its verified URL as `origin`; run `git push -u origin main` from the **clean** repository only. Verify its files, history, visibility, links and license display on GitHub. No push or remote change is authorized by this document itself.
6. When the actual report arrives, review its contents and permissions, place it at `docs/technical-report.pdf`, update the README with a working relative link, and validate before a later approved commit. Draft promotion text only after the release and its claims are reviewed.

## Outstanding decisions

- Author's ownership confirmation and original-code Apache-2.0 approval; treatment of data and documentation.
- Third-party rights, provenance manifest privacy and distribution review, including the incidental zero-valued field.
- Fresh repository name, owner, archival destination and access controls, and explicit authorization for all remote actions.
- Final technical report and unresolved async compatibility limitations.
