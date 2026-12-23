"""Differential checks for the pinned PR #7103 and lazy FAISS variants."""
import argparse
import hashlib
import json
import os
import socket
import tempfile
import uuid
from pathlib import Path
from unittest.mock import patch

os.environ["MEM0_TELEMETRY"] = "false"
os.environ.setdefault("MEM0_DIR", "/tmp/memorybench-mem0-profile-state")

import numpy as np
from mem0.vector_stores.faiss import FAISS


def no_network(*_args, **_kwargs):
    raise RuntimeError("network disabled in local validation")


def store_at(path, strategy="cosine", dims=2):
    return FAISS(
        collection_name="lazy-diff",
        path=str(path),
        distance_strategy=strategy,
        embedding_model_dims=dims,
    )


def output_shape(results):
    return [
        {"id": item.id, "score": item.score, "payload": item.payload,
         "id_type": type(item.id).__name__, "score_type": type(item.score).__name__,
         "payload_type": type(item.payload).__name__}
        for item in results
    ]


def run(path):
    source = Path(FAISS.__module__.replace(".", "/") + ".py")
    source_bytes = Path(__import__("mem0.vector_stores.faiss", fromlist=["__file__"]).__file__).read_bytes()
    variant = "lazy" if "# Preserve PR #7103's full-index candidate ranking" in source_bytes.decode() else "pr7103"
    report = {"variant": variant, "source_sha256": hashlib.sha256(source_bytes).hexdigest(), "tests": []}
    with tempfile.TemporaryDirectory(prefix="1cf-correctness-", dir="/tmp") as tmp, \
            patch.object(socket.socket, "connect", no_network), \
            patch.object(socket.socket, "connect_ex", no_network):
        # Existing frozen adversarial fixture, including selective late-ranked records.
        fixture_path = Path("experiments/phase1c/fixtures/filtered-v1.json")
        raw = fixture_path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == "336634035114ecf8b999b7f89d37ce6805c01d5a2130c3af89a81747a47d6a91"
        fixture = json.loads(raw)
        for case_i, case in enumerate(fixture["cases"]):
            store = store_at(Path(tmp) / f"frozen-{case_i}", "cosine", 2)
            store.insert([r["vector"] for r in case["records"]],
                         [r["metadata"] for r in case["records"]],
                         [r["id"] for r in case["records"]])
            got = store.search("q", case["query"], top_k=10, filters=case["filters"])
            assert [x.id for x in got] == case["expected_top10"]
            report["tests"].append({"name": f"frozen-{case_i}", "ok": True, "count": len(got)})

        # Seeded randomized differential workload with equality, list and missing-key filters.
        rng = np.random.default_rng(6192026)
        n, dim = 128, 16
        vectors = rng.normal(size=(n, dim)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        ids = [f"rnd-{i:03}" for i in range(n)]
        payloads = [{"group": i % 8, "tag": ["a", "b", "c"][i % 3], "rank": i} for i in range(n)]
        store = store_at(Path(tmp) / "random", "cosine", dim)
        store.insert(vectors.tolist(), payloads, ids)
        random_ok = 0
        for qi in range(40):
            q = rng.normal(size=dim).astype(np.float32)
            q /= np.linalg.norm(q)
            filters = ({"group": qi % 8} if qi % 3 == 0 else
                       {"tag": ["a", "c"]} if qi % 3 == 1 else
                       {"missing": 1})
            k = (1, 5, 10)[qi % 3]
            eligible = [i for i, p in enumerate(payloads)
                        if ("group" in filters and p["group"] == filters["group"])
                        or ("tag" in filters and p["tag"] in filters["tag"])]
            scores = vectors @ q
            expected = sorted(eligible, key=lambda i: (-float(scores[i]), i))[:k]
            got = store.search("q", q.tolist(), top_k=k, filters=filters)
            assert [x.id for x in got] == [ids[i] for i in expected]
            assert np.allclose([x.score for x in got], [scores[i] for i in expected], atol=2e-6)
            random_ok += 1
        report["tests"].append({"name": "seeded-randomized", "ok": True, "queries": random_ok})

        # Every supported distance strategy and score conversion.
        for strategy in ("cosine", "inner_product", "euclidean"):
            p = Path(tmp) / strategy
            s = store_at(p, strategy, 2)
            vv = [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [-1.0, 0.0]]
            pp = [{"scope": "no"}, {"scope": "yes", "nested": {"x": 1}},
                  {"scope": "yes", "tags": ["a", "b"]}, {"scope": "yes"}]
            ii = [f"{strategy}-{i}" for i in range(4)]
            s.insert(vv, pp, ii)
            got = s.search("q", [1.0, 0.0], top_k=5,
                           filters={"scope": "yes"})
            assert [x.id for x in got] == [ii[1], ii[2], ii[3]]
            assert [x.payload for x in got] == [pp[1], pp[2], pp[3]]
            report["tests"].append({"name": f"distance-{strategy}", "ok": True,
                                    "result_types": output_shape(got)})

        # Empty, absent metadata, list/equality edge behavior and top-k boundaries.
        empty = store_at(Path(tmp) / "empty", "inner_product", 2)
        assert empty.search("q", [1, 0], top_k=10, filters={"scope": "yes"}) == []
        report["tests"].append({"name": "empty-collection-invalid-faiss-index", "ok": True})
        s = store_at(Path(tmp) / "edges", "inner_product", 2)
        s.insert([[1, 0], [0.9, 0.1], [0.8, 0.2]],
                 [{}, {"tag": "x"}, {"tag": "y"}], ["empty", "x", "y"])
        assert [x.id for x in s.search("q", [1, 0], 10, {"tag": "x"})] == ["empty", "x"]
        assert s.search("q", [1, 0], 0, {"tag": "x"}) == []
        assert [x.id for x in s.search("q", [1, 0], 1, {"tag": ["x", "y"]})] == ["empty"]
        # Match the provider's established behavior: empty payloads pass any filter.
        report["tests"].append({"name": "empty-payload-list-topk", "ok": True})

        # Existing lifecycle behavior: insert, update (payload + vector), reopen, delete.
        p = Path(tmp) / "lifecycle"
        s = store_at(p, "cosine", 2)
        s.insert([[1, 0]], [{"scope": "yes", "v": 1}], ["life"])
        s.update("life", vector=[0, 1], payload={"scope": "yes", "v": 2})
        assert s.search("q", [0, 1], 1, {"scope": "yes"})[0].payload == {"scope": "yes", "v": 2}
        del s
        s = store_at(p, "cosine", 2)
        assert s.get("life").payload == {"scope": "yes", "v": 2}
        s.delete("life")
        assert s.search("q", [0, 1], 1, {"scope": "yes"}) == []
        report["tests"].append({"name": "insert-update-reopen-delete", "ok": True})

        # Missing index mapping / payload are skipped by both implementations.
        s = store_at(Path(tmp) / "missing", "inner_product", 2)
        s.insert([[1, 0], [.9, .1]], [{"scope": "yes"}, {"scope": "yes"}], ["m0", "m1"])
        del s.index_to_id[0]
        s.docstore.pop("m1")
        assert s.search("q", [1, 0], 10, {"scope": "yes"}) == []
        report["tests"].append({"name": "missing-mapping-payload", "ok": True})

    out = Path(path)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"variant": variant, "tests": len(report["tests"]), "output": str(out)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    run(parser.parse_args().output)
