
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait
from functools import lru_cache
import hashlib
import math
import re
from pathlib import Path
from threading import Lock
from time import perf_counter
import unicodedata

from langchain_core.documents import Document

from RAG.document_loader import load_documents
from RAG.text_cleaner import clean_documents
from RAG.chunking import split_documents
from RAG.vector_db import COLLECTION_NAME

load_dotenv()

CHROMA_PATH = Path(__file__).resolve().parent / "chroma_db"

query_embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    task_type="RETRIEVAL_QUERY"
)

_RETRIEVAL_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="rag-retrieval")


@lru_cache(maxsize=1)
def get_retriever():

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_PATH),
        embedding_function=query_embeddings
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 12}
    )

    return retriever


def _terms(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=1)
def _cleaned_pages() -> tuple[Document, ...]:
    return tuple(clean_documents(load_documents()))


@lru_cache(maxsize=1)
def _lexical_corpus() -> tuple[list[Document], list[list[str]], dict[str, float], float]:
    documents = split_documents(list(_cleaned_pages()))
    tokenized = [_terms(document.page_content) for document in documents]
    doc_freq: dict[str, int] = {}
    for tokens in tokenized:
        for term in set(tokens):
            doc_freq[term] = doc_freq.get(term, 0) + 1
    count = max(len(documents), 1)
    idf = {
        term: max(0.0, math.log(1 + (count - freq + 0.5) / (freq + 0.5)))
        for term, freq in doc_freq.items()
    }
    average_length = sum(map(len, tokenized)) / count
    return documents, tokenized, idf, average_length


def _bm25_search(
    question: str, k: int = 12, metadata_filter: dict | None = None
) -> list[Document]:
    documents, tokenized, idf, average_length = _lexical_corpus()
    query_terms = _terms(question)
    scores = []
    k1, b = 1.5, 0.75
    for index, tokens in enumerate(tokenized):
        if not _matches_metadata(documents[index], metadata_filter):
            continue
        frequencies: dict[str, int] = {}
        for token in tokens:
            frequencies[token] = frequencies.get(token, 0) + 1
        length_norm = k1 * (1 - b + b * len(tokens) / max(average_length, 1))
        score = sum(
            idf.get(term, 0.0)
            * frequencies.get(term, 0)
            * (k1 + 1)
            / (frequencies.get(term, 0) + length_norm)
            for term in query_terms
        )
        scores.append((score, index))
    return [documents[index] for score, index in sorted(scores, reverse=True)[:k] if score > 0]


def _matches_metadata(document: Document, metadata_filter: dict | None) -> bool:
    """Apply the supported equality filters consistently to local retrieval."""
    if not metadata_filter:
        return True
    metadata = document.metadata
    for field, expected in metadata_filter.items():
        if field == "source_name":
            actual = Path(str(metadata.get("source", ""))).name
        elif field == "page_label":
            actual = str(metadata.get("page_label", ""))
            expected = str(expected)
        else:
            actual = metadata.get(field)
        if actual != expected:
            return False
    return True


def _chroma_filter(metadata_filter: dict | None) -> dict | None:
    """Translate user-facing page/source filters to fields in the existing index."""
    if not metadata_filter:
        return None
    filters = {}
    source_name = metadata_filter.get("source_name")
    if source_name is not None:
        sources = {
            str(document.metadata.get("source", ""))
            for document in _lexical_corpus()[0]
            if Path(str(document.metadata.get("source", ""))).name == source_name
        }
        if not sources:
            return {"source": "__no_matching_source__"}
        if len(sources) == 1:
            filters["source"] = next(iter(sources))
        else:
            filters["source"] = {"$in": sorted(sources)}
    for field, value in metadata_filter.items():
        if field == "source_name":
            continue
        if field == "page_label":
            try:
                filters["page"] = int(value) - 1
            except (TypeError, ValueError):
                return {"page": -1}
        elif field in {"source", "page", "title"}:
            filters[field] = value
        else:
            raise ValueError(f"Unsupported document metadata filter: {field}")
    if not filters:
        return None
    if len(filters) == 1:
        return filters
    return {"$and": [{field: value} for field, value in filters.items()]}


@lru_cache(maxsize=1)
def _parent_documents() -> dict[tuple[str, int], Document]:
    parents = _cleaned_pages()
    return {
        (str(document.metadata.get("source", "")), int(document.metadata.get("page", -1))): document
        for document in parents
    }


def _expand_to_parents(children: list[Document]) -> list[Document]:
    """Return one complete PDF page for each matched child chunk."""
    if not children:
        return []
    parents = _parent_documents()
    expanded = []
    seen = set()
    for child in children:
        key = (str(child.metadata.get("source", "")), int(child.metadata.get("page", -1)))
        parent = parents.get(key, child)
        if key not in seen:
            expanded.append(parent)
            seen.add(key)
    return expanded


def _rrf(rankings: list[list[Document]], limit: int = 3) -> list[Document]:
    scores: dict[tuple[str, str], float] = {}
    docs: dict[tuple[str, str], Document] = {}
    for ranking in rankings:
        for rank, document in enumerate(ranking, start=1):
            key = (document.page_content, str(document.metadata.get("page_label", "")))
            scores[key] = scores.get(key, 0.0) + 1 / (60 + rank)
            docs[key] = document
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [docs[key] for key in ordered[:limit]]


def _normalize_query(query: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", query).split())


def _embedding_config_key(embedding_client) -> tuple:
    # Scope entries to this configured client instance as well as public model
    # settings and a one-way credential fingerprint, without retaining secrets.
    credential = getattr(embedding_client, "google_api_key", None)
    if hasattr(credential, "get_secret_value"):
        credential = credential.get_secret_value()
    credential_fingerprint = (
        hashlib.sha256(str(credential).encode("utf-8")).hexdigest()
        if credential is not None else None
    )
    return (
        id(embedding_client),
        getattr(embedding_client, "model", None),
        getattr(embedding_client, "task_type", None),
        getattr(embedding_client, "output_dimensionality", None),
        getattr(embedding_client, "project", None),
        getattr(embedding_client, "location", None),
        getattr(embedding_client, "base_url", None),
        getattr(embedding_client, "api_version", None),
        credential_fingerprint,
    )


class QueryEmbeddingCache:
    """Small in-memory LRU with single-flight handling for concurrent misses."""

    def __init__(self, maxsize: int = 512):
        self.maxsize = maxsize
        self._values: OrderedDict[tuple, tuple[float, ...]] = OrderedDict()
        self._inflight: dict[tuple, Future] = {}
        self._lock = Lock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, query: str, embedding_client) -> tuple[tuple[float, ...], float, str]:
        normalized = _normalize_query(query)
        if not normalized:
            raise ValueError("Cannot embed an empty query")
        key = (_embedding_config_key(embedding_client), normalized)
        owner = False
        with self._lock:
            cached = self._values.get(key)
            if cached is not None:
                self._values.move_to_end(key)
                self._hits += 1
                return cached, 0.0, "hit"
            future = self._inflight.get(key)
            if future is None:
                future = Future()
                self._inflight[key] = future
                self._misses += 1
                owner = True
            else:
                self._hits += 1

        if not owner:
            vector, embedding_seconds = future.result()
            return vector, embedding_seconds, "coalesced"

        started = perf_counter()
        try:
            raw_vector = embedding_client.embed_query(normalized)
            vector = tuple(float(value) for value in raw_vector)
            if not vector or not all(math.isfinite(value) for value in vector):
                raise ValueError("Embedding provider returned an empty or non-finite vector")
            embedding_seconds = perf_counter() - started
            with self._lock:
                self._values[key] = vector
                self._values.move_to_end(key)
                if len(self._values) > self.maxsize:
                    self._values.popitem(last=False)
                    self._evictions += 1
                self._inflight.pop(key, None)
                future.set_result((vector, embedding_seconds))
            return vector, embedding_seconds, "miss"
        except Exception as error:
            with self._lock:
                self._inflight.pop(key, None)
                future.set_exception(error)
            raise

    def stats(self) -> dict[str, int | float]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "size": len(self._values),
                "maxsize": self.maxsize,
                "hit_rate": self._hits / total if total else 0.0,
            }

    def clear(self, reset_stats: bool = True) -> None:
        with self._lock:
            self._values.clear()
            if reset_stats:
                self._hits = self._misses = self._evictions = 0


_QUERY_EMBEDDING_CACHE = QueryEmbeddingCache(maxsize=512)


def get_query_embedding_cache_stats() -> dict[str, int | float]:
    return _QUERY_EMBEDDING_CACHE.stats()


def clear_query_embedding_cache() -> None:
    _QUERY_EMBEDDING_CACHE.clear()


def _timed_bm25(question: str, metadata_filter: dict | None):
    started = perf_counter()
    documents = _bm25_search(question, metadata_filter=metadata_filter)
    return documents, perf_counter() - started, started, perf_counter()


def _timed_dense(question: str, metadata_filter: dict | None):
    branch_started = perf_counter()
    vector, embedding_seconds, cache_status = _QUERY_EMBEDDING_CACHE.get(question, query_embeddings)
    dense_started = perf_counter()
    documents = get_retriever().vectorstore.similarity_search_by_vector(
        list(vector), k=12, filter=_chroma_filter(metadata_filter)
    )
    dense_seconds = perf_counter() - dense_started
    return documents, embedding_seconds, dense_seconds, cache_status, branch_started, perf_counter()


def retrieve_documents(
    question: str,
    metadata_filter: dict | None = None,
    diagnostics: dict | None = None,
):
    total_started = perf_counter()
    if metadata_filter:
        unsupported = set(metadata_filter) - {"source_name", "source", "page", "page_label", "title"}
        if unsupported:
            raise ValueError(f"Unsupported document metadata filter: {sorted(unsupported)[0]}")
    retriever = get_retriever()
    dense_enabled = retriever.vectorstore._collection.count() > 0

    bm25_future = _RETRIEVAL_EXECUTOR.submit(_timed_bm25, question, metadata_filter)
    dense_future = (
        _RETRIEVAL_EXECUTOR.submit(_timed_dense, question, metadata_filter)
        if dense_enabled else None
    )
    futures = [bm25_future] + ([dense_future] if dense_future is not None else [])
    wait(futures)
    # Calling result() propagates errors from either retriever; we never silently
    # fuse a partial result set and present it as a complete hybrid search.
    lexical_documents, bm25_seconds, bm25_started, bm25_finished = bm25_future.result()
    if dense_future is not None:
        (dense_documents, embedding_seconds, dense_seconds, cache_status,
         dense_started, dense_finished) = dense_future.result()
    else:
        dense_documents = []
        embedding_seconds = dense_seconds = 0.0
        cache_status = "not_used"
        dense_started = dense_finished = 0.0

    rrf_started = perf_counter()
    fused = _rrf([dense_documents, lexical_documents], limit=24) if dense_enabled else lexical_documents
    filtered_fused = [document for document in fused if _matches_metadata(document, metadata_filter)]
    rrf_seconds = perf_counter() - rrf_started
    expansion_started = perf_counter()
    results = _expand_to_parents(filtered_fused)[:3]
    expansion_seconds = perf_counter() - expansion_started

    if diagnostics is not None:
        diagnostics.update({
            "query_embedding_seconds": embedding_seconds,
            "dense_retrieval_seconds": dense_seconds,
            "bm25_retrieval_seconds": bm25_seconds,
            "rrf_seconds": rrf_seconds,
            "parent_expansion_seconds": expansion_seconds,
            "total_retrieval_seconds": perf_counter() - total_started,
            "cache_status": cache_status,
            "cache_stats": get_query_embedding_cache_stats(),
            "retrieval_branches_overlapped": bool(
                dense_enabled and max(bm25_started, dense_started) < min(bm25_finished, dense_finished)
            ),
        })
    return results


