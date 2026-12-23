"""Offline realistic-text workload using the pinned all-MiniLM model."""
import argparse
import hashlib
import json
import os
import platform
import resource
import socket
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_SNAPSHOT = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots" / MODEL_REVISION
DATA_ROOT = Path("/tmp/memorybench-1cg")
QUERY_TEXTS = [
    "Which database was chosen for the project's financial ledger and why?",
    "What authentication flow protects the public API?",
    "Which deployment platform runs the background event processor?",
    "What timeout was changed after the gateway retry incident?",
    "Which test framework and fixture style does the team prefer?",
    "What is the developer's preference for pull request size and review notes?",
    "Which API response format is used for validation errors?",
    "What queue handles asynchronous image processing?",
    "Which schema field stores the customer organization identifier?",
    "What was the previous storage choice before the migration?",
    "Which service uses Redis for short-lived session state?",
    "What version of the runtime is pinned in the deployment container?",
    "How does the service verify signed webhook requests?",
    "What change fixed the daylight-saving timestamp bug?",
    "Which monitoring signal exposed the slow database query?",
    "What naming convention is preferred for database migrations?",
    "Which framework is used for the internal administration endpoint?",
    "What is the documented rollback procedure for the release?",
    "Which dependency was removed after the compatibility issue?",
    "How are personal preferences separated from project decisions?",
]

PROJECTS = ["Atlas Ledger", "Borealis Studio", "Cedar Dispatch", "Drift Metrics", "Ember Archive",
            "Fjord Console", "Grove Scheduler", "Harbor Identity", "Indigo Catalog", "Juniper Billing",
            "Kestrel Gateway", "Lumen Search", "Mosaic Events", "Northstar Notes", "Orbit Inventory",
            "Prairie Health", "Quartz Reports", "Raven Webhooks", "Solstice Media", "Timber Workbench"]
LANGUAGES = ["Python 3.12", "Go 1.23", "TypeScript", "Rust", "Kotlin", "Java 21"]
FRAMEWORKS = ["FastAPI", "Django", "Starlette", "Spring Boot", "NestJS", "Axum", "Flask"]
DATABASES = ["PostgreSQL 16", "SQLite", "MySQL 8", "DynamoDB", "CockroachDB", "MongoDB", "Qdrant"]
INFRA = ["Kubernetes", "Fly.io", "AWS ECS", "systemd services", "Cloud Run", "Nomad", "a local container host"]
AUTH = ["OIDC with PKCE", "rotating API tokens", "mTLS service identity", "signed session cookies", "JWT with short expiry"]
QUEUES = ["Redis Streams", "NATS JetStream", "SQS", "RabbitMQ", "a Postgres outbox", "Kafka"]
TESTS = ["pytest with small fixtures", "table-driven tests", "contract tests with recorded responses",
         "property tests for parsers", "isolated integration tests", "a fast unit suite before deployment"]
PREFERENCES = ["keep pull requests narrow and explain trade-offs", "prefer explicit types and readable names",
               "avoid adding dependencies for a one-line helper", "write migration notes before changing storage",
               "keep user preferences separate from project facts", "include a rollback step in deployment notes"]
INCIDENTS = ["a retry storm caused duplicate webhook delivery", "a timezone conversion shifted a scheduled job",
             "connection pooling exhausted database slots", "a cache key omitted the tenant identifier",
             "a deployment used an incompatible token audience", "an index rebuild stalled the write path",
             "a background worker acknowledged a message too early"]
SCHEMA = ["tenant_key", "workspace_id", "event_version", "external_reference", "owner_kind", "effective_at"]
DECISIONS = ["the earlier Redis-only design was superseded by PostgreSQL as the source of truth",
             "a synchronous upload endpoint was replaced with an asynchronous job",
             "the first authentication draft was retired in favor of OIDC",
             "the old integer identifier remains readable during migration",
             "the service now validates payloads before publishing events"]


def model_instance():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(MODEL_SNAPSHOT), device="cpu", local_files_only=True)


def generate_records(count=10000):
    import random
    rng = random.Random(1062026)
    records = []
    styles = [
        "For {project}, the team records that {fact}. The service is written in {language} with {framework}.",
        "Decision history for {project}: {decision}. The current API uses {auth}; its main datastore is {db}.",
        "Resolved incident in {project}: {incident}. Follow-up work added {test} and deploys through {infra}.",
        "Developer note for {project}: {pref}. The schema keeps the stable identifier in `{schema}` and uses {queue} for jobs.",
        "In {project}, {fact}. The previous implementation was reviewed after {incident}; the current runtime is {language}.",
        "Implementation history: {project} moved to {db}; {decision}. Operations run on {infra} and use {test}.",
        "API contract for {project}: {auth}, {schema}, and {fact}. Background work is routed through {queue}.",
    ]
    for i in range(count):
        project = PROJECTS[i % len(PROJECTS)]
        language = rng.choice(LANGUAGES)
        framework = rng.choice(FRAMEWORKS)
        db = rng.choice(DATABASES)
        infra = rng.choice(INFRA)
        auth = rng.choice(AUTH)
        queue = rng.choice(QUEUES)
        test = rng.choice(TESTS)
        pref = rng.choice(PREFERENCES)
        incident = rng.choice(INCIDENTS)
        schema = rng.choice(SCHEMA)
        decision = rng.choice(DECISIONS)
        fact = rng.choice([
            f"the ledger uses {db} for transaction history",
            f"API errors follow the problem-details JSON contract",
            f"the webhook signature is checked before queue publication",
            f"the worker retries at most four times with jitter",
            f"the account table stores its tenant key in `{schema}`",
            f"{pref}",
            f"the last change resolved {incident}",
        ])
        text = rng.choice(styles).format(**locals())
        # Vary payload size while keeping the text-to-vector content identical.
        blob_size = (4096 if i % 257 == 0 else 1024 if i % 61 == 0 else 128 if i % 17 == 0 else 0)
        records.append({
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"memorybench-1cg/{i}")),
            "text": text,
            "project": project,
            "category": rng.choice(["decision", "bugfix", "api", "preference", "schema", "operations"]),
            "agent_id": f"agent-{i % 4}",
            "run_id": f"run-{i % 7}",
            "payload_blob_size": blob_size,
            "payload_blob": "z" * blob_size,
        })
    return records


def prepare():
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    data_path = DATA_ROOT / "memory-records.jsonl"
    vectors_path = DATA_ROOT / "embeddings-10000.npz"
    manifest_path = Path("results/phase1c/1cg-provenance.json")
    if any(p.exists() for p in (data_path, vectors_path, manifest_path)):
        raise FileExistsError("refusing to overwrite Phase 1C-G artifacts")
    records = generate_records()
    data_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    torch = __import__("torch")
    torch.set_num_threads(1)
    model_load_start = time.perf_counter_ns()
    model = model_instance()
    model_load_ns = time.perf_counter_ns() - model_load_start
    texts = [r["text"] for r in records]
    embed_start = time.perf_counter_ns()
    vectors = model.encode(texts, batch_size=64, show_progress_bar=False,
                           normalize_embeddings=True, convert_to_numpy=True)
    doc_embed_ns = time.perf_counter_ns() - embed_start
    query_start = time.perf_counter_ns()
    q = model.encode(QUERY_TEXTS, batch_size=32, show_progress_bar=False,
                     normalize_embeddings=True, convert_to_numpy=True)
    query_embed_ns = time.perf_counter_ns() - query_start
    vectors = np.asarray(vectors, dtype=np.float32)
    q = np.asarray(q, dtype=np.float32)
    if vectors.shape != (10000, 384) or q.shape != (len(QUERY_TEXTS), 384):
        raise AssertionError("embedding dimensions changed")
    if np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1)) > 2e-6:
        raise AssertionError("document vectors are not normalized")
    if np.max(np.abs(np.linalg.norm(q, axis=1) - 1)) > 2e-6:
        raise AssertionError("query vectors are not normalized")
    scope_layouts = {}
    for n in (1000, 10000):
        rng = np.random.default_rng(1062026 + n)
        natural = np.zeros(n, dtype=bool)
        natural[rng.choice(n, size=n // 10, replace=False)] = True
        score_matrix = q @ vectors[:n].T
        # One fixed query-independent target cohort: records least similar to
        # the complete query workload are selected to make scoped matches late.
        max_sim = score_matrix.max(axis=0)
        adversarial = np.zeros(n, dtype=bool)
        adversarial[np.argsort(max_sim, kind="stable")[:n // 10]] = True
        scope_layouts[str(n)] = {"natural_target": natural, "adversarial_target": adversarial}
    np.savez_compressed(vectors_path, vectors=vectors, query_vectors=q,
                        **{f"{n}_{name}": mask for n, layout in scope_layouts.items() for name, mask in layout.items()})
    ranks = {}
    for n, layout in scope_layouts.items():
        scores = q @ vectors[:int(n)].T
        adv = layout["adversarial_target"]
        per_query = []
        for row in scores:
            sorted_idx = np.argsort(-row, kind="stable")
            rank_by_id = np.empty(len(row), dtype=np.int32)
            rank_by_id[sorted_idx] = np.arange(len(row))
            per_query.append(float(np.median(rank_by_id[adv]) / len(row)))
        ranks[n] = per_query
    model_file = MODEL_SNAPSHOT / "model.safetensors"
    manifest = {
        "version": "1cg-realistic-v1", "created_utc_date": "2026-12-22",
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "model_license_reported": "Apache-2.0", "model_weight_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "execution_device": "cpu", "torch_cuda_available": bool(torch.cuda.is_available()),
        "dimension": 384, "dtype": "float32", "normalized": True,
        "record_count": len(records), "query_count": len(QUERY_TEXTS),
        "query_texts": QUERY_TEXTS, "record_jsonl_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "embedding_npz_sha256": hashlib.sha256(vectors_path.read_bytes()).hexdigest(),
        "generation_seed": 1062026, "layout_seeds": {"1000": 1063026, "10000": 1072026},
        "adversarial_median_global_rank_fraction_per_query": ranks,
        "document_embedding_ms": doc_embed_ns / 1e6, "query_embedding_batch_ms": query_embed_ns / 1e6,
        "model_load_ms": model_load_ns / 1e6,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"records": len(records), "vectors": list(vectors.shape),
                      "model_load_ms": manifest["model_load_ms"],
                      "document_embedding_ms": manifest["document_embedding_ms"],
                      "query_embedding_batch_ms": manifest["query_embedding_batch_ms"],
                      "manifest": str(manifest_path)}))


def deny_network(*_args, **_kwargs):
    raise RuntimeError("network disabled in local experiment")


def load_artifacts(size):
    manifest_path = Path("results/phase1c/1cg-provenance.json")
    manifest = json.loads(manifest_path.read_text())
    data_path = DATA_ROOT / "memory-records.jsonl"
    vectors_path = DATA_ROOT / "embeddings-10000.npz"
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != manifest["record_jsonl_sha256"]:
        raise ValueError("record artifact hash mismatch")
    if hashlib.sha256(vectors_path.read_bytes()).hexdigest() != manifest["embedding_npz_sha256"]:
        raise ValueError("embedding artifact hash mismatch")
    records = [json.loads(line) for line in data_path.read_text().splitlines()[:size]]
    with np.load(vectors_path) as pack:
        vectors = pack["vectors"][:size].copy()
        qvectors = pack["query_vectors"].copy()
        masks = {layout: pack[f"{size}_{layout}_target"].copy()
                 for layout in ("natural", "adversarial")}
    return manifest, records, vectors, qvectors, masks


def make_payloads(records, target_mask):
    payloads = []
    for row, target in zip(records, target_mask):
        payloads.append({
            "user_id": "target" if target else f"user-{int(row['id'][-1], 16) % 9}",
            "agent_id": row["agent_id"], "run_id": row["run_id"], "project": row["project"],
            "category": row["category"], "data": row["text"],
            "history": {"record_kind": row["category"], "source": "synthetic", "flags": ["stable-id", "local"]},
            "payload_blob": row["payload_blob"],
        })
    return payloads


def exact_expected(vectors, query_vectors, target_mask, k=10):
    result = []
    for q in query_vectors:
        sims = vectors @ q
        eligible = np.flatnonzero(target_mask)
        order = eligible[np.argsort(-sims[eligible], kind="stable")[:k]]
        result.append((order.tolist(), sims[order].astype(float).tolist()))
    return result


def matches_exact_with_boundary_ties(got_ids, expected_indices, expected_scores,
                                     ids, vectors, query_vector, target_mask, k=10):
    """Accept backend-specific order only for numerically tied exact scores."""
    wanted = [ids[i] for i in expected_indices]
    if got_ids == wanted:
        return True
    if len(got_ids) != min(k, int(target_mask.sum())) or len(set(got_ids)) != len(got_ids):
        return False
    id_to_index = {value: i for i, value in enumerate(ids)}
    try:
        got_indices = [id_to_index[value] for value in got_ids]
    except KeyError:
        return False
    if not all(target_mask[i] for i in got_indices):
        return False
    expected_set = set(expected_indices)
    got_set = set(got_indices)
    if got_set == expected_set:
        actual = vectors[got_indices] @ query_vector
        return all(abs(float(a) - float(b)) <= 1e-7
                   for a, b in zip(actual, expected_scores))
    if not expected_indices:
        return False
    boundary = float(expected_scores[-1])
    sims = vectors @ query_vector
    tie_set = set(np.flatnonzero(np.abs(sims - boundary) <= 1e-7).tolist())
    tie_set &= set(np.flatnonzero(target_mask).tolist())
    return (got_set - expected_set <= tie_set and
            expected_set - got_set <= tie_set and
            len(got_set) == len(expected_set))


def profile(args):
    manifest, records, vectors, qvectors, masks = load_artifacts(args.size)
    scope_target = masks[args.layout]
    target = (scope_target if args.filter_mode == "scope" else
              np.ones(args.size, dtype=bool))
    filter_config = {"user_id": "target"} if args.filter_mode == "scope" else None
    payloads = make_payloads(records, scope_target)
    ids = [r["id"] for r in records]
    qvector_lists = [vector.tolist() for vector in qvectors]
    expected = exact_expected(vectors, qvectors, target)
    root = Path(args.output)
    if root.exists():
        raise FileExistsError(root)
    output = root
    output.parent.mkdir(parents=True, exist_ok=True)
    variant = "lazy" if b"# Preserve PR #7103's full-index candidate ranking" in Path(
        __import__("mem0.vector_stores.faiss", fromlist=["__file__"]).__file__).read_bytes() else "pr7103"
    thread_conf = {k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    with tempfile.TemporaryDirectory(prefix="1cg-", dir="/tmp") as tmp, \
            patch.object(socket.socket, "connect", deny_network), \
            patch.object(socket.socket, "connect_ex", deny_network):
        from mem0.vector_stores.faiss import FAISS
        rss_before_index = rss_kib()
        backend_init_start = time.perf_counter_ns()
        store = FAISS(collection_name="1cg-realistic", path=str(Path(tmp) / "index"),
                      distance_strategy="cosine", embedding_model_dims=384)
        backend_init_ns = time.perf_counter_ns() - backend_init_start
        rss_after_backend_init = rss_kib()
        t0 = time.perf_counter_ns()
        store.insert(vectors.tolist(), payloads, ids)
        index_insert_ns = time.perf_counter_ns() - t0
        rss_after_index = rss_kib()
        results = []
        schedule_rng = np.random.default_rng(76000 + args.size + (0 if args.layout == "natural" else 1))
        schedule = [schedule_rng.permutation(len(QUERY_TEXTS)).tolist() for _ in range(args.rounds)]

        real_mem = None
        embedder = None
        model_load_ns = None
        memory_init_ns = None
        if args.mode in ("mem0-real", "mem0-cached"):
            local_model = None
            if args.mode == "mem0-real":
                import torch
                torch.set_num_threads(1)
                model_t0 = time.perf_counter_ns()
                local_model = model_instance()
                model_load_ns = time.perf_counter_ns() - model_t0

            class LocalMiniLM:
                def __init__(self):
                    self.query_embed_ns = []
                    self.batch_embed_ns = []
                def embed(self, text, memory_action=None):
                    t = time.perf_counter_ns()
                    qi = QUERY_TEXTS.index(text)
                    if local_model is None:
                        value = qvectors[qi].copy()
                    else:
                        value = local_model.encode([text], normalize_embeddings=True,
                                                   show_progress_bar=False, convert_to_numpy=True)[0]
                        value = np.asarray(value, dtype=np.float32)
                    if float(np.max(np.abs(value - qvectors[qi]))) > 2e-5:
                        raise AssertionError("local query embedding differs from cached vector")
                    self.query_embed_ns.append(time.perf_counter_ns() - t)
                    return value.tolist()
                def embed_batch(self, texts, memory_action="search"):
                    t = time.perf_counter_ns()
                    if local_model is None:
                        values = [qvectors[QUERY_TEXTS.index(text)] for text in texts]
                    else:
                        values = local_model.encode(texts, batch_size=32, normalize_embeddings=True,
                                                    show_progress_bar=False, convert_to_numpy=True)
                    self.batch_embed_ns.append(time.perf_counter_ns() - t)
                    return np.asarray(values, dtype=np.float32).tolist()
            embedder = LocalMiniLM()
            from mem0 import Memory
            from unittest.mock import patch as mock_patch
            config = {"vector_store": {"provider": "faiss", "config": {
                "collection_name": "1cg-realistic", "path": str(Path(tmp) / "index"),
                "distance_strategy": "cosine", "embedding_model_dims": 384}},
                "history_db_path": str(Path(tmp) / "history.db")}
            with mock_patch("mem0.memory.main.EmbedderFactory.create", return_value=embedder), \
                    mock_patch("mem0.memory.main.LlmFactory.create", return_value=object()), \
                    mock_patch("mem0.memory.main.VectorStoreFactory.create", return_value=store):
                memory_init_start = time.perf_counter_ns()
                real_mem = Memory.from_config(config)
                memory_init_ns = time.perf_counter_ns() - memory_init_start

        def run_query(qi):
            if args.mode == "provider":
                return store.search(QUERY_TEXTS[qi], qvector_lists[qi], top_k=10,
                                    filters=filter_config)
            return real_mem.search(QUERY_TEXTS[qi], filters=filter_config,
                                   top_k=10, threshold=0.0)

        def unpack_results(raw):
            hits = raw if args.mode == "provider" else raw["results"]
            if args.mode == "provider":
                return [str(item.id) for item in hits], [float(item.score) for item in hits]
            return [str(item["id"]) for item in hits], [float(item["score"]) for item in hits]

        warm_order = list(range(len(QUERY_TEXTS)))
        for qi in warm_order:
            got_ids, _ = unpack_results(run_query(qi))
            exp_ids, exp_scores = expected[qi]
            if not matches_exact_with_boundary_ties(
                    got_ids, exp_ids, exp_scores, ids, vectors, qvectors[qi], target):
                raise AssertionError(f"warmup exact filtered oracle mismatch for query {qi}: "
                                     f"got={got_ids[:12]} expected={[ids[i] for i in exp_ids[:12]]}")
        timed_order = [qi for group in schedule for qi in group]
        embedding_cursor = len(embedder.query_embed_ns) if embedder is not None else 0
        for call_i, qi in enumerate(timed_order):
            t0 = time.perf_counter_ns()
            raw_results = run_query(qi)
            elapsed = time.perf_counter_ns() - t0
            got_ids, got_scores = unpack_results(raw_results)
            exp_ids, exp_scores = expected[qi]
            wanted = [ids[i] for i in exp_ids]
            exact = matches_exact_with_boundary_ties(
                got_ids, exp_ids, exp_scores, ids, vectors, qvectors[qi], target)
            if not exact:
                raise AssertionError(f"timed exact filtered oracle mismatch variant={variant} q={qi}")
            score_delta = (max((abs(a-b) for a, b in zip(got_scores, exp_scores)), default=0.0)
                           if args.mode == "provider" else None)
            if score_delta is not None and score_delta > 2e-5:
                raise AssertionError(f"provider score mismatch variant={variant} q={qi}: {score_delta}")
            results.append({"call": call_i, "query_id": qi, "latency_ns": elapsed,
                            "ids": got_ids, "scores": got_scores,
                            "expected_ids": wanted, "exact_order": got_ids == wanted,
                            "tie_equivalent": exact and got_ids != wanted,
                            "oracle_correct": exact,
                            "vector_score_max_abs_delta": score_delta,
                            "out_of_scope": any(not target[ids.index(i)] for i in got_ids),
                            "duplicate_count": len(got_ids) - len(set(got_ids))})
        embed_ns = []
        batch_embed_ns = []
        if embedder is not None:
            embed_ns = embedder.query_embed_ns[embedding_cursor:]
            batch_embed_ns = list(embedder.batch_embed_ns)
            if len(embed_ns) != len(timed_order):
                raise AssertionError(f"expected one query embedding per search, saw {len(embed_ns)}")
        output.parent.mkdir(parents=True, exist_ok=True)
        record_rank_fraction = []
        for qi, q in enumerate(qvectors):
            sim = vectors @ q
            ranks = np.argsort(-sim, kind="stable")
            rank_lookup = np.empty(len(ranks), dtype=np.int32)
            rank_lookup[ranks] = np.arange(len(ranks))
            record_rank_fraction.append(float(np.median(rank_lookup[target]) / len(target)))
        data = {
            "phase": "1cg-realistic-v2", "variant": variant, "mode": args.mode,
            "run": args.run, "size": args.size, "layout": args.layout,
            "filter_mode": args.filter_mode, "filter": filter_config,
            "eligible_count": int(target.sum()),
            "top_k": 10, "query_count": len(QUERY_TEXTS), "rounds": args.rounds,
            "warmup_calls": len(warm_order), "timed_calls": len(results),
            "model": {"id": MODEL_ID, "revision": MODEL_REVISION,
                      "device": "cpu", "local_inference_in_timing": args.mode == "mem0-real",
                      "cached_query_vectors": args.mode == "mem0-cached",
                      "model_load_ns_excluded": model_load_ns},
            "source_path": str(Path(__import__("mem0.vector_stores.faiss", fromlist=["__file__"]).__file__).resolve()),
            "source_sha256": hashlib.sha256(Path(__import__("mem0.vector_stores.faiss", fromlist=["__file__"]).__file__).read_bytes()).hexdigest(),
            "artifact_manifest_sha256": hashlib.sha256(Path("results/phase1c/1cg-provenance.json").read_bytes()).hexdigest(),
            "backend_init_ns_excluded": backend_init_ns,
            "index_insert_ns_excluded": index_insert_ns,
            "index_build_plus_init_ns_excluded": backend_init_ns + index_insert_ns,
            "memory_object_init_ns_excluded": memory_init_ns,
            "rss_before_backend_init_kib": rss_before_index,
            "rss_after_backend_init_kib": rss_after_backend_init,
            "rss_after_index_insert_kib": rss_after_index,
            "rss_after_search_kib": rss_kib(),
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "timing_boundary": ("FAISS.search only; cached query-vector list prepared before timer; ID/score extraction after timer"
                                if args.mode == "provider" else
                                "Memory.search public call including its embedder and internal result formatting; post-call ID/score extraction excluded"),
            "host": platform.platform(), "loadavg": os.getloadavg(), "threads": thread_conf,
            "median_global_target_rank_fraction_by_query": record_rank_fraction,
            "query_embedding_latencies_ns": embed_ns,
            "entity_batch_embedding_latencies_ns": batch_embed_ns, "calls": results,
        }
        output.write_text(json.dumps(data, indent=2) + "\n")
    print(output)


def rss_kib():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "provider", "mem0-cached", "mem0-real"))
    parser.add_argument("--size", type=int, choices=(1000, 10000))
    parser.add_argument("--layout", choices=("natural", "adversarial"))
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--filter-mode", choices=("scope", "none"), default="scope")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    else:
        if args.size is None or args.layout is None or args.output is None:
            parser.error("profile modes require --size, --layout, and --output")
        _rss_before = rss_kib()
        profile(args)
