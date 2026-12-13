
from pathlib import Path
import hashlib
from langchain_chroma import Chroma

from RAG.embeddings import embeddings

CHROMA_PATH = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "inventory_documents_clean"


def create_vector_store(chunks):
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PATH),
    )
    ids = []
    occurrences = {}
    for chunk in chunks:
        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        content_hash = hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest()
        key = (source, page, content_hash)
        occurrence = occurrences.get(key, 0)
        occurrences[key] = occurrence + 1
        stable_key = f"{source}|{page}|{content_hash}|{occurrence}"
        ids.append(hashlib.sha256(stable_key.encode("utf-8")).hexdigest())
    # Stable IDs make repeated indexing idempotent rather than duplicating chunks.
    vector_store.add_documents(chunks, ids=ids)
    return vector_store

