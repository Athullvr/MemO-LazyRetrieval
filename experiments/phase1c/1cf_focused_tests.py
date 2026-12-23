"""Focused public-API regressions for the lazy FAISS filtered-search branch."""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mem0.vector_stores.faiss import FAISS


class LazyMaterializationContractTests(unittest.TestCase):
    def make_store(self, path: Path, strategy="euclidean", dims=2):
        return FAISS(collection_name="phase1cf-tests", path=str(path),
                     distance_strategy=strategy, embedding_model_dims=dims)

    def test_filtered_matches_beyond_old_top_k_times_two_window(self):
        with tempfile.TemporaryDirectory(prefix="1cf-test-") as root:
            store = self.make_store(Path(root) / "index")
            vectors = [[0.01 * (i + 1), 0.0] for i in range(15)] + [[10.0 + i, 0.0] for i in range(5)]
            ids = [f"other-{i}" for i in range(15)] + [f"target-{i}" for i in range(5)]
            payloads = [{"user_id": "other", "payload": "irrelevant"} for _ in range(15)]
            payloads += [{"user_id": "target", "payload": {"nested": [i, "kept"]}} for i in range(5)]
            store.insert(vectors, payloads, ids)
            got = store.search("", [0.0, 0.0], top_k=5, filters={"user_id": "target"})
            self.assertEqual([x.id for x in got], [f"target-{i}" for i in range(5)])
            self.assertEqual([x.payload for x in got], payloads[-5:])
            self.assertTrue(all(x.score is not None for x in got))

    def test_unfiltered_branch_and_filter_list_semantics(self):
        with tempfile.TemporaryDirectory(prefix="1cf-test-") as root:
            store = self.make_store(Path(root) / "index", "inner_product")
            payloads = [
                {"scope": "target", "project": "alpha", "nested": {"flag": True}, "large": "x" * 4096},
                {"scope": "target", "project": "beta", "nested": {"flag": True}},
                {"scope": "other", "project": "alpha"},
                {},
            ]
            vectors = [[1, 0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3]]
            ids = ["a", "b", "c", "empty"]
            store.insert(vectors, payloads, ids)
            filtered = store.search("", [1, 0], top_k=8,
                                    filters={"scope": "target", "project": ["alpha", "beta"]})
            # Empty payloads historically pass filters through _apply_filters().
            self.assertEqual([x.id for x in filtered], ["a", "b", "empty"])
            self.assertEqual(type(filtered[0].payload), dict)
            self.assertEqual(len(filtered[0].payload["large"]), 4096)
            self.assertEqual([x.id for x in store.search("", [1, 0], top_k=2)], ["a", "b"])
            self.assertEqual(store.search("", [1, 0], top_k=0, filters={"scope": "target"}), [])
            no_match = self.make_store(Path(root) / "no-match", "inner_product")
            no_match.insert([[1, 0]], [{"scope": "present"}], ["one"])
            self.assertEqual(no_match.search("", [1, 0], top_k=10, filters={"scope": "missing"}), [])

    def test_empty_collection_and_tied_scores(self):
        with tempfile.TemporaryDirectory(prefix="1cf-test-") as root:
            empty = self.make_store(Path(root) / "empty", "inner_product")
            self.assertEqual(empty.search("", [1, 0], 10, {"scope": "target"}), [])
            store = self.make_store(Path(root) / "ties", "inner_product")
            store.insert([[1, 0], [1, 0], [1, 0], [0, 1]],
                         [{"scope": "target"}, {"scope": "other"}, {"scope": "target"}, {"scope": "target"}],
                         ["t1", "out", "t2", "t3"])
            got = store.search("", [1, 0], 3, {"scope": "target"})
            self.assertEqual(set(x.id for x in got), {"t1", "t2", "t3"})
            self.assertEqual(len({round(float(x.score), 6) for x in got[:2]}), 1)
            self.assertNotIn("out", [x.id for x in got])

    def test_concurrent_read_only_searches(self):
        with tempfile.TemporaryDirectory(prefix="1cf-test-") as root:
            store = self.make_store(Path(root) / "index", "cosine")
            vectors = [[1.0, i / 200.0] for i in range(100)]
            ids = [f"id-{i}" for i in range(100)]
            payloads = [{"scope": "target" if i % 10 == 0 else "other", "rank": i} for i in range(100)]
            store.insert(vectors, payloads, ids)

            def search(_):
                return [x.id for x in store.search("", [1, 0], 5, {"scope": "target"})]

            expected = search(0)
            with ThreadPoolExecutor(max_workers=4) as pool:
                rows = list(pool.map(search, range(20)))
            self.assertTrue(all(row == expected for row in rows))


if __name__ == "__main__":
    unittest.main(verbosity=2)
