import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from time import sleep, perf_counter
from unittest.mock import patch

from langchain_core.documents import Document

from evaluation.metrics import aggregate_metrics, retrieval_metrics
from RAG import retriever as rag_retriever
from RAG.retriever import (
    QueryEmbeddingCache,
    _bm25_search,
    _chroma_filter,
    _expand_to_parents,
    _matches_metadata,
    _rrf,
    retrieve_documents,
)
from RAG.text_cleaner import clean_documents


class RagBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._document_loader_patch = patch.object(
            rag_retriever,
            "load_documents",
            return_value=[
                Document(
                    page_content=(
                        "A reorder point trigger prompts a purchase when inventory reaches "
                        "the reorder level. Monitor stock and reorder at this threshold."
                    ),
                    metadata={
                        "source": r"C:\fixtures\inventory-management-pdf.pdf",
                        "page": 8,
                        "page_label": "9",
                    },
                )
            ],
        )
        self._document_loader_patch.start()
        rag_retriever._cleaned_pages.cache_clear()
        rag_retriever._lexical_corpus.cache_clear()
        rag_retriever._parent_documents.cache_clear()

    def tearDown(self) -> None:
        self._document_loader_patch.stop()
        rag_retriever._cleaned_pages.cache_clear()
        rag_retriever._lexical_corpus.cache_clear()
        rag_retriever._parent_documents.cache_clear()

    class FakeEmbeddings:
        def __init__(self, model="fake-model", vector=(1.0, 2.0), delay=0.0):
            self.model = model
            self.task_type = "RETRIEVAL_QUERY"
            self.output_dimensionality = None
            self.vector = vector
            self.delay = delay
            self.calls = 0
            self.queries = []
            self.lock = Lock()

        def embed_query(self, query):
            with self.lock:
                self.calls += 1
                self.queries.append(query)
            if self.delay:
                sleep(self.delay)
            if isinstance(self.vector, Exception):
                raise self.vector
            return self.vector

    def test_cleaner_collapses_whitespace_without_removing_letter_s(self) -> None:
        document = Document(page_content="Safety   stock\nprotects businesses")
        cleaned = clean_documents([document])
        self.assertEqual(cleaned[0].page_content, "Safety stock protects businesses")

    def test_retrieval_metrics(self) -> None:
        metrics = retrieval_metrics([3, 2, 9], [2, 3])
        self.assertAlmostEqual(metrics["recall_at_k"], 1.0)
        self.assertAlmostEqual(metrics["precision_at_k"], 2 / 3)
        self.assertAlmostEqual(metrics["mrr"], 1.0)
        self.assertGreater(metrics["ndcg_at_k"], 0.9)

    def test_aggregate_metrics(self) -> None:
        self.assertEqual(
            aggregate_metrics([{"recall_at_k": 1.0}, {"recall_at_k": 0.0}]),
            {"recall_at_k": 0.5},
        )

    def test_bm25_ranks_exact_terms_and_rrf_deduplicates(self) -> None:
        results = _bm25_search("reorder point trigger", k=3)
        self.assertTrue(results)
        self.assertEqual(results[0].metadata.get("page_label"), "9")
        fused = _rrf([results, results], limit=3)
        self.assertEqual(len(fused), len({(d.page_content, d.metadata.get("page_label")) for d in fused}))

    def test_metadata_filters_match_source_and_human_page_label(self) -> None:
        document = Document(
            page_content="reorder point",
            metadata={"source": r"C:\\docs\\inventory.pdf", "page": 8, "page_label": "9"},
        )
        self.assertTrue(_matches_metadata(document, {"source_name": "inventory.pdf", "page_label": 9}))
        self.assertFalse(_matches_metadata(document, {"page_label": 10}))
        filtered = _bm25_search("reorder point trigger", metadata_filter={"page_label": 9})
        self.assertTrue(filtered)
        self.assertTrue(all(doc.metadata.get("page_label") == "9" for doc in filtered))
        translated = _chroma_filter({"source_name": "inventory-management-pdf.pdf", "page_label": 9})
        self.assertEqual(translated["$and"][1], {"page": 8})

    def test_parent_child_retrieval_expands_and_deduplicates_pages(self) -> None:
        source = str(_bm25_search("reorder point trigger", k=1)[0].metadata["source"])
        child_metadata = {"source": source, "page": 8, "page_label": "9"}
        children = [
            Document(page_content="matched child chunk one", metadata=child_metadata),
            Document(page_content="matched child chunk two", metadata=child_metadata),
        ]
        parents = _expand_to_parents(children)
        self.assertEqual(len(parents), 1)
        self.assertEqual(parents[0].metadata.get("page_label"), "9")
        self.assertGreater(len(parents[0].page_content), len(children[0].page_content))

    def test_query_embedding_cache_normalizes_and_reuses_vectors(self) -> None:
        cache = QueryEmbeddingCache(maxsize=2)
        embedder = self.FakeEmbeddings()
        first, _, first_status = cache.get("  reorder\n point  ", embedder)
        second, second_time, second_status = cache.get("reorder point", embedder)
        self.assertEqual(first, second)
        self.assertEqual(first_status, "miss")
        self.assertEqual(second_status, "hit")
        self.assertEqual(second_time, 0.0)
        self.assertEqual(embedder.calls, 1)
        self.assertEqual(embedder.queries, ["reorder point"])

        lru_cache = QueryEmbeddingCache(maxsize=1)
        lru_embedder = self.FakeEmbeddings()
        lru_cache.get("first", lru_embedder)
        lru_cache.get("second", lru_embedder)
        lru_cache.get("first", lru_embedder)
        self.assertEqual(lru_cache.stats()["evictions"], 2)
        self.assertEqual(lru_cache.stats()["misses"], 3)

    def test_embedding_cache_scopes_configs_and_does_not_cache_failures(self) -> None:
        cache = QueryEmbeddingCache(maxsize=2)
        first_model = self.FakeEmbeddings(model="model-a")
        second_model = self.FakeEmbeddings(model="model-b")
        cache.get("same query", first_model)
        cache.get("same query", second_model)
        self.assertEqual(first_model.calls, 1)
        self.assertEqual(second_model.calls, 1)

        failing = self.FakeEmbeddings(vector=RuntimeError("provider unavailable"))
        with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
            cache.get("retry me", failing)
        failing.vector = (3.0, 4.0)
        _, _, status = cache.get("retry me", failing)
        self.assertEqual(status, "miss")
        self.assertEqual(failing.calls, 2)

        invalid = self.FakeEmbeddings(vector=(float("nan"),))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            cache.get("invalid vector", invalid)
        invalid.vector = (5.0, 6.0)
        self.assertEqual(cache.get("invalid vector", invalid)[2], "miss")

    def test_concurrent_identical_embedding_misses_are_coalesced(self) -> None:
        cache = QueryEmbeddingCache(maxsize=8)
        embedder = self.FakeEmbeddings(delay=0.05)
        with ThreadPoolExecutor(max_workers=5) as executor:
            results = list(executor.map(lambda _: cache.get("same query", embedder), range(5)))
        self.assertEqual(embedder.calls, 1)
        self.assertTrue(all(result[0] == (1.0, 2.0) for result in results))
        self.assertEqual(cache.stats()["misses"], 1)
        self.assertEqual(cache.stats()["hits"], 4)

    def test_dense_and_bm25_branches_overlap_and_receive_same_query(self) -> None:
        barrier = Barrier(2)
        seen_queries = []

        class FakeCollection:
            def count(self):
                return 1

        class FakeVectorStore:
            _collection = FakeCollection()

        class FakeRetriever:
            vectorstore = FakeVectorStore()

        def slow_bm25(question, metadata_filter):
            seen_queries.append(question)
            started = perf_counter()
            barrier.wait(timeout=2)
            sleep(0.02)
            return [], 0.02, started, perf_counter()

        def slow_dense(question, metadata_filter):
            seen_queries.append(question)
            started = perf_counter()
            barrier.wait(timeout=2)
            sleep(0.02)
            return [], 0.01, 0.02, "hit", started, perf_counter()

        diagnostics = {}
        with (
            patch.object(rag_retriever, "get_retriever", return_value=FakeRetriever()),
            patch.object(rag_retriever, "_timed_bm25", side_effect=slow_bm25),
            patch.object(rag_retriever, "_timed_dense", side_effect=slow_dense),
        ):
            retrieve_documents("shared query", diagnostics=diagnostics)
        self.assertEqual(seen_queries, ["shared query", "shared query"])
        self.assertTrue(diagnostics["retrieval_branches_overlapped"])

    def test_retrieval_branch_errors_are_not_silently_ignored(self) -> None:
        class FakeCollection:
            def count(self):
                return 1

        class FakeVectorStore:
            _collection = FakeCollection()

        class FakeRetriever:
            vectorstore = FakeVectorStore()

        def failed_dense(question, metadata_filter):
            raise RuntimeError("dense retrieval unavailable")

        with (
            patch.object(rag_retriever, "get_retriever", return_value=FakeRetriever()),
            patch.object(rag_retriever, "_timed_bm25", return_value=([], 0.0, 1.0, 1.1)),
            patch.object(rag_retriever, "_timed_dense", side_effect=failed_dense),
            self.assertRaisesRegex(RuntimeError, "dense retrieval unavailable"),
        ):
            retrieve_documents("shared query")


if __name__ == "__main__":
    unittest.main()
