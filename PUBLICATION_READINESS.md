# Final publication readiness

## Assessment: CLEARED locally — awaiting authenticated GitHub migration

The 231-file clean release candidate (219 selected experiment, fixture, patch, and result files plus 12 root and documentation files) passed the final content, privacy, integrity, and attribution review on 2026-12-23. Apache-2.0 is finalized for original materials owned and authorized by Athul V.R.; third-party materials remain governed by their own terms. No local home paths, credentials, emails, IP addresses, binary artifacts, or Moss code/SDK/data are present in the tracked tree or reachable commit history.

Remote migration and publication are **pending authenticated GitHub access** in the execution environment (the `gh` CLI is not installed and no GitHub token or credential helper is available in the non-interactive shell). Unauthenticated GitHub checks confirmed:

- `Athullvr/MemO-LazyRetrieval`: exists, repository ID `1504766960`, currently `public`, default branch `main`, 0 forks, 0 stars.
- `Athullvr/MemO-Moss-private-archive`: HTTP 404 unauthenticated (availability must be re-confirmed authenticated before rename).
- Original local repository refs: only `refs/heads/main` (`f7232fed5575ed09546f0ec65e87217c0c3f86ad`), already matching `origin/main` (no extra branches, tags, or stashes).

## Content, privacy, and integrity verification

- **Byte-for-byte provenance:** All 219 selected experiment, fixture, patch, and result files match the original repository byte-for-byte (0 mismatches).
- **Schema and hashes:** All 207 JSON files parse cleanly (206 under `results/phase1c/` plus `experiments/phase1c/fixtures/filtered-v1.json`). All 84 `raw_artifacts` SHA-256 hashes, `summary_sha256` (`d91678221202f5757cf80aa578e4adb163c528880c348f8a14ac0646055dbf28`), and the 4 `measurement_code` hashes (including lazy patch SHA-256 `aea9ddaf9d4bb21b47c016fc244f4f1b19c32dc0afca69f7aad9b1c759ace4fe`) match `results/phase1c/1cg2-environment.json`.
- **Metrics:** Recomputed pooled P50 medians (300 timed calls across 3 processes per configuration) match every row in [README.md](README.md) exactly:
  - Provider 1k natural: 1.5784 → 0.1407 ms (11.22x)
  - Provider 10k natural: 25.5858 → 1.5711 ms (16.29x)
  - Provider 10k adversarial: 25.8168 → 2.4065 ms (10.73x)
  - `Memory.search` real embeddings 1k natural: 10.7820 → 9.0119 ms (1.20x)
  - `Memory.search` real embeddings 10k natural: 34.8677 → 10.8845 ms (3.20x)
  - `Memory.search` real embeddings 10k adversarial: 35.3148 → 12.2475 ms (2.88x)
  - Unfiltered provider controls: 1k 0.0530 → 0.0537 ms (0.99x); 10k 0.6583 → 0.6762 ms (0.97x)
- **Allocation probe:** `1cg-allocation-10000-natural-b.json` and `-c.json` record 10,000 vs. 10 payload copies / `OutputData` constructions and traced Python allocation peak of 7,880,957 vs. 129,261 bytes (98.36% reduction), not total process memory or FAISS native buffers.
- **Content & secrets scan (all 231 tracked files, 32.56 MB):** 0 binary files, 0 private-key markers, 0 GitHub/AWS/OpenAI/Google/Slack tokens, 0 bearer tokens, 0 credential assignments, 0 email addresses, 0 IPv4 addresses, and 0 copyright/proprietary/confidential notices in any of the 219 experiment/result files.
- **Paths and historical refs:** All local home-directory paths were removed from documentation (this document previously contained one illustrative path). Raw JSON files contain only generic `/tmp/memorybench-*` paths, platform kernel string `Linux-7.2.15-4-omarchy-x86_64-with-glibc2.44`, and CPU model `13th Gen Intel(R) Core(TM) i5-13450HX`. No backup, `.env`, `.markdown-collab`, or Moss paths appear in any of the 232 unique paths across the clean repository's Git history.
- **Incidental historical metadata:** `results/phase1c/1cg2-environment.json` retains `constraints_observed` with zero-valued provenance counters (including `moss_cloud_calls: 0` and `celestin_changes: 0`). It contains no Moss data, code, or measurements and is preserved byte-for-byte.
- **Links and citation:** All relative Markdown links across all 9 `.md` files resolve cleanly (0 broken links). `CITATION.cff` includes `license: Apache-2.0`, `repository-code`, and corrected `MemO-LazyRetrieval` casing.
- **Disclosed test/evidence gaps:** Final 40/40 console output was not independently preserved. Unchanged lazy variant fails the upstream test mocking private helper `_parse_output`. Async search and metadata update test timeouts remain unresolved.

## Licensing and attribution

- [LICENSE](LICENSE) retains the complete upstream Mem0 Apache-2.0 license text, including **Copyright [2023] [Taranjeet Singh]**.
- [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md) credits Mem0 (pinned commit `01e71093f862b7a76d83384433f7be3a955da06e`), PR #7103 (xu-jia-ming), PR #7067 (rajatnagda45), and `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0). No model weights, dependency binaries, or full upstream checkout are bundled.
- Original project materials owned and authorized by Athul V.R. are licensed under Apache-2.0. This notice is not formal legal advice.

## Private preservation and exclusions

The complete original repository, including Git history and ignored files (`.env`, `.markdown-collab/`, Moss-related work), is archived locally at `publication-work/private-backup/original-repository.tar` outside this Git tree. A private copy of the generated corpus and embeddings resides in `publication-work/private-backup/memorybench-1cg/`. Neither is tracked in this repository and **must never be uploaded**, even to a private GitHub repository. See [RELEASE_MANIFEST.md](RELEASE_MANIFEST.md) for the full included/excluded inventory.

## GitHub migration procedure (requires authenticated GitHub access)

Run these commands in an authenticated shell (`gh auth login` + `gh auth setup-git`). Stop immediately if repository ID is not `1504766960`, if `MemO-Moss-private-archive` already exists, or if visibility verification fails. Do not force-push, delete the original repository, or upload the local backup.

```sh
OWNER='Athullvr'
CURRENT_REPO='MemO-LazyRetrieval'
ARCHIVE_REPO='MemO-Moss-private-archive'
PUBLIC_REPO='MemO-LazyRetrieval'
EXPECTED_ID='1504766960'
CLEAN="$PWD"   # run from publication-work/MemO-LazyRetrieval

# 1. Verify account, repository ID, and archive name availability
gh auth status
gh api "repos/$OWNER/$CURRENT_REPO" --jq '{id, full_name, private, visibility, default_branch}'
# Confirm id == 1504766960 before continuing.
gh api "repos/$OWNER/$ARCHIVE_REPO" >/dev/null 2>&1 && { echo "STOP: archive name exists"; exit 1; } || true

# 2. Make existing repo ID 1504766960 private, verify, and rename
gh repo edit "$OWNER/$CURRENT_REPO" --visibility private --accept-visibility-change-consequences
gh api "repos/$OWNER/$CURRENT_REPO" --jq '{id, full_name, private, visibility}'
# Confirm private == true before renaming.
gh repo rename "$ARCHIVE_REPO" --repo "$OWNER/$CURRENT_REPO"
gh api "repos/$OWNER/$ARCHIVE_REPO" --jq '{id, full_name, private, visibility, default_branch}'
# Confirm id == 1504766960 and private == true.

# 3. Create fresh private repository and push only the clean candidate
gh repo create "$OWNER/$PUBLIC_REPO" --private
git -C "$CLEAN" remote add origin "https://github.com/$OWNER/$PUBLIC_REPO.git"
git -C "$CLEAN" push -u origin main
gh api "repos/$OWNER/$PUBLIC_REPO" --jq '{id, full_name, private, visibility, default_branch}'
# Confirm new id != 1504766960 and private == true.

# 4. Publish new clean repository and verify unauthenticated access
gh repo edit "$OWNER/$PUBLIC_REPO" --visibility public --accept-visibility-change-consequences
curl -fsSI "https://github.com/$OWNER/$PUBLIC_REPO" | head -n 5
curl -fsS "https://api.github.com/repos/$OWNER/$ARCHIVE_REPO" -o /dev/null -w 'archive_unauth_http=%{http_code}\n'
# Expect 200 on new public repo and 404 on private archive.
```

## Remaining open item

- *Optimizing Filtered Retrieval in Mem0: An Experimental Study of Lazy Result Materialization in FAISS* PDF (`docs/technical-report.pdf`) is not yet available and is not linked until supplied.
