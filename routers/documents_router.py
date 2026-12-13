from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from RAG.document_loader import DOCUMENTS_PATH
from services.security import get_current_user


router = APIRouter(prefix="/documents", tags=["Documents"], dependencies=[Depends(get_current_user)])
MAX_PDF_BYTES = 20 * 1024 * 1024


def _document_info(path: Path) -> dict:
    return {"id": path.name, "filename": path.name, "size_bytes": path.stat().st_size}


@router.get("/")
def list_documents():
    DOCUMENTS_PATH.mkdir(parents=True, exist_ok=True)
    return [_document_info(path) for path in sorted(DOCUMENTS_PATH.glob("*.pdf"))]


@router.post("/", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    if Path(file.filename or "").suffix.lower() != ".pdf":
        raise HTTPException(status_code=415, detail="Only PDF files are supported")
    content = await file.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF is larger than 20 MB")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF")
    DOCUMENTS_PATH.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid4().hex}.pdf"
    destination = DOCUMENTS_PATH / safe_name
    destination.write_bytes(content)
    from RAG.retriever import _lexical_corpus
    _lexical_corpus.cache_clear()
    return _document_info(destination)


@router.post("/reindex")
def reindex_documents():
    from RAG.ingetsion_pipeline import ingest_documents

    try:
        vector_store = ingest_documents()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Document indexing is temporarily unavailable") from exc
    return {"indexed_chunks": vector_store._collection.count()}


@router.delete("/{document_id}")
def delete_document(document_id: str):
    if Path(document_id).name != document_id or not document_id.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Invalid document identifier")
    path = DOCUMENTS_PATH / document_id
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Document not found")
    source = str(path.resolve())
    path.unlink()
    try:
        from langchain_chroma import Chroma
        from RAG.vector_db import CHROMA_PATH, COLLECTION_NAME
        store = Chroma(collection_name=COLLECTION_NAME, persist_directory=str(CHROMA_PATH))
        rows = store._collection.get(where={"source": source}, include=["metadatas"])
        if rows["ids"]:
            store._collection.delete(ids=rows["ids"])
    except Exception:
        pass
    from RAG.retriever import _lexical_corpus
    _lexical_corpus.cache_clear()
    return {"message": "Document deleted"}
