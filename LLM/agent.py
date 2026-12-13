
from langchain.agents import create_agent

from LLM.LLMs import llm
from LLM.tools import inventory_tools
from LLM.prompts import inventory_prompt
from LLM.memory import checkpointer


system_message = inventory_prompt.messages[0].prompt.template


agent = create_agent(
    model=llm,
    tools=inventory_tools,
    system_prompt=system_message,
    checkpointer=checkpointer
)

