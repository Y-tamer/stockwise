
from RAG.retriever import get_retriever


retriever = get_retriever()


question = "When should a business reorder its products?"


results = retriever.invoke(question)


print("\nRetrieved Documents:\n")

for i, document in enumerate(results, start=1):

    print(f"Document {i}:")
    print(document.page_content)

    print("\nMetadata:")
    print(document.metadata)

    print("-" * 60)
