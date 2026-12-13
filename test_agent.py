
from LLM.agent import agent


response = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "How many units do we currently have in stock?"
            }
        ]
    }
)


print(response["messages"][-1].content)
