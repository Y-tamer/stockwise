
from LLM.LLMs import llm


def rewrite_query(question: str):

    prompt = f"""
    You are an expert at improving search queries for
    an inventory management knowledge base.

    Rewrite the user's question into a clear and specific
    search query that will help retrieve relevant information
    from inventory management documents.

    Rules:
    - Preserve the original meaning and intent.
    - Keep important keywords and concepts.
    - Remove unnecessary conversational wording.
    - Do not answer the question.
    - Return only the rewritten search query.

    User question:
    {question}
    """

    response = llm.invoke(prompt)

    content = response.content

    if isinstance(content, list):
        rewritten_query = "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    else:
        rewritten_query = content

    return rewritten_query.strip()

