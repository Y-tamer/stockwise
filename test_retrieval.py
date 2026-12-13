
from RAG.retriever import retrieve_documents

question = "When should I buy more stock to avoid running out of products?"

results = retrieve_documents(question)

print("\nOriginal Question:")
print(question)

print("\nNumber of Reranked Documents:", len(results))

print("\nReranked Documents:\n")

for i, document in enumerate(results, start=1):

    print(f"Document {i}:")
    print(document.page_content)

    print("\nMetadata:")
    print(document.metadata)

    print("-" * 60)





