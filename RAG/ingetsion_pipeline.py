
import time

from RAG.document_loader import load_documents
from RAG.text_cleaner import clean_documents
from RAG.chunking import split_documents
from RAG.vector_db import create_vector_store


def ingest_documents():

    documents = load_documents()
    print("Loaded pages:", len(documents))

    cleaned_documents = clean_documents(documents)
    print("Cleaned pages:", len(cleaned_documents))

    chunks = split_documents(cleaned_documents)
    print("Generated chunks:", len(chunks))

    # Keep each indexing batch below Gemini's free-tier per-minute embedding
    # limit. Persist each batch immediately so reruns remain idempotent.
    batch_size = 70
    vector_store = None
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vector_store = create_vector_store(batch)
        indexed = min(start + len(batch), len(chunks))
        print(f"Indexed chunks: {indexed}/{len(chunks)}")
        if indexed < len(chunks):
            time.sleep(65)

    return vector_store



if __name__ == "__main__":
    ingest_documents()
