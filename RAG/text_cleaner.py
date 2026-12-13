import re

def clean_documents(documents) :
    for document in documents :
        text = re.sub(r"\s+", " ", document.page_content)
        text=text.strip()
        document.page_content=text

    return documents
