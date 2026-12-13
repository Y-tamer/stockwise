
from pydantic import BaseModel, Field

from LLM.LLMs import llm


class RerankResult(BaseModel):
    ranked_indices: list[int] = Field(
        description="Document indices ordered from most relevant to least relevant"
    )


def rerank_documents(question: str, documents: list):

    if not documents:
        return []

    document_text = ""

    for i, document in enumerate(documents):
        document_text += f"""
        Document index: {i}
        Content: {document.page_content}
        """

    prompt = f"""
    You are an expert document relevance evaluator.

    Your task is to rank the following documents according
    to how relevant they are to the user's original question.

    Original question:
    {question}

    Documents:
    {document_text}

    Instructions:
    - Rank documents from most relevant to least relevant.
    - Consider how directly each document answers the question.
    - Do not rewrite or modify the documents.
    - Include every document index exactly once.
    - Return only the ranked document indices.
    """

    structured_llm = llm.with_structured_output(RerankResult)

    result = structured_llm.invoke(prompt)

    ranked_documents = []

    for index in result.ranked_indices:
        document = documents[index]
        ranked_documents.append(document)

    return ranked_documents[:3]
