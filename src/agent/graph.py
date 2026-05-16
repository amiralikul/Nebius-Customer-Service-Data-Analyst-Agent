import os
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

from .state import AgentState

NEBIUS_BASE_URL = "https://api.studio.nebius.com/v1/"
MODEL = "meta-llama/Llama-3.3-70B-Instruct"



def build_graph():
    llm = ChatOpenAI(
        base_url=NEBIUS_BASE_URL,
        api_key=os.environ["NEBIUS_API_KEY"],
        model=MODEL,
    )

    def call_model(state: AgentState) -> AgentState:
        response = llm.invoke(state.messages)
        return AgentState(messages=[response])

    builder = StateGraph(AgentState)
    builder.add_node("model", call_model)
    builder.add_edge(START, "model")
    builder.add_edge("model", END)
    return builder.compile()
