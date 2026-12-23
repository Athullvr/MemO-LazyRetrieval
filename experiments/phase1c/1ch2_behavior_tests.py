"""Provider behavior checks shared by the PR and lazy variants."""

import os
import tempfile
from unittest.mock import patch

import pytest

import mem0.vector_stores.faiss as faiss_provider
from mem0.vector_stores.faiss import FAISS


def test_filtered_materializes_only_accepted_candidates():
    with tempfile.TemporaryDirectory() as path:
        store = FAISS(collection_name="behavior", path=path, embedding_model_dims=2, distance_strategy="euclidean")
        payloads = [{"scope": "other"}, {"scope": "target"}, {"scope": "target"}, {"scope": "other"}]
        store.insert([[0, 0], [1, 0], [2, 0], [3, 0]], payloads, ["o", "a", "b", "c"])
        with patch.object(faiss_provider, "OutputData", wraps=faiss_provider.OutputData) as construct:
            rows = store.search("", [0, 0], top_k=2, filters={"scope": "target"})
        assert [r.id for r in rows] == ["a", "b"]
        expected = {"lazy": 2, "baseline": 4}[os.environ.get("LAZYRECALL_VARIANT", "lazy")]
        assert construct.call_count == expected


def test_filtered_payload_copy_and_inherited_empty_behavior():
    with tempfile.TemporaryDirectory() as path:
        store = FAISS(collection_name="payload", path=path, embedding_model_dims=2, distance_strategy="euclidean")
        store.insert(
            [[0, 0], [1, 0], [2, 0], [3, 0]],
            [{}, {"scope": "target", "nested": {"v": 1}}, {"scope": "other"}, {"scope": "target"}],
            ["empty", "kept", "other", "missing"],
        )
        store.docstore.pop("missing")
        rows = store.search("", [0, 0], top_k=4, filters={"scope": "target"})
        assert [r.id for r in rows] == ["empty", "kept"]
        assert [r.score for r in rows] == pytest.approx([1.0, 0.5])
        assert rows[1].payload == {"scope": "target", "nested": {"v": 1}}
        assert rows[1].payload is not store.docstore["kept"]
        assert rows[1].payload["nested"] is store.docstore["kept"]["nested"]


def test_unfiltered_still_calls_parse_output():
    with tempfile.TemporaryDirectory() as path:
        store = FAISS(collection_name="behavior", path=path, embedding_model_dims=2, distance_strategy="euclidean")
        store.insert([[1, 0]], [{"scope": "target"}], ["a"])
        with patch.object(store, "_parse_output", wraps=store._parse_output) as parser:
            rows = store.search("", [0, 0], top_k=1)
        assert [r.id for r in rows] == ["a"]
        assert rows[0].score == pytest.approx(0.5)
        parser.assert_called_once()
