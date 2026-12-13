
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


DOCUMENTS_PATH = Path(__file__).resolve().parent.parent / "documents"


def load_documents():

    documents = []

    for pdf_file in DOCUMENTS_PATH.glob("*.pdf"):

        loader = PyPDFLoader(str(pdf_file))

        pages = loader.load()

        documents.extend(pages)

    return documents

