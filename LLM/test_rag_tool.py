
from LLM.tools import search_inventory_knowledge


question = "How is the reorder point calculated?"


result = search_inventory_knowledge.invoke(
    {
        "question": question
    }
)


print("\nRAG Tool Result:\n")
print(result)
