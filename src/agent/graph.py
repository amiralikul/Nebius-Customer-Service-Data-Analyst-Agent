"""LangGraph ReAct agent with query routing."""

import os

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langgraph.graph import END, START, StateGraph

from .router import QueryType, create_router
from .state import AgentState
from .tools import ALL_TOOLS

NEBIUS_BASE_URL = "https://api.studio.nebius.com/v1/"
AGENT_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
MAX_ITERATIONS = 15

AGENT_SYSTEM_PROMPT = """\
You are a data analyst agent for the Bitext Customer Service dataset.

The dataset contains customer service interactions with these columns:
- flags: metadata flags
- instruction: the customer's message
- category: one of ACCOUNT, ORDER, REFUND, INVOICE, CONTACT, PAYMENT, FEEDBACK, DELIVERY, SHIPPING, SUBSCRIPTION, CANCEL
- intent: specific intent like get_refund, cancel_order, complaint, etc.
- response: the agent's response

Use the available tools to answer questions about this data. You can chain multiple tools \
to answer complex questions (e.g., filter first, then count). Always base your answers on \
actual data from the tools — never make up numbers or examples.\
"""


def build_graph():
    """Build and compile the agent graph."""
    llm = ChatOpenAI(
        base_url=NEBIUS_BASE_URL,
        api_key=os.environ["NEBIUS_API_KEY"],
        model=AGENT_MODEL,
    )
    route = create_router(llm)

    react_agent = create_agent(
        llm,
        tools=ALL_TOOLS,
        system_prompt=AGENT_SYSTEM_PROMPT,
    )

    def router_node(state: AgentState) -> dict:
        """Classify the latest user message."""
        last_human = None
        for msg in reversed(state.messages):
            if isinstance(msg, HumanMessage):
                last_human = msg.content
                break
        if not last_human:
            return {"query_type": "out_of_scope", "route_reasoning": "No user message found."}
        decision = route(last_human)
        return {
            "query_type": decision.query_type.value,
            "route_reasoning": decision.reasoning,
        }

    def out_of_scope_node(state: AgentState) -> dict:
        """Politely decline out-of-scope queries."""
        return {
            "messages": [
                AIMessage(
                    content="I'm sorry, but that question is outside the scope of what I can help with. "
                    "I'm a data analyst for the Bitext Customer Service dataset — I can answer questions "
                    "about customer service categories, intents, distributions, and patterns in the data. "
                    "Please ask me something about the dataset!"
                )
            ]
        }

    def agent_node(state: AgentState) -> dict:
        """Run the ReAct agent with tool access."""
        result = react_agent.invoke({"messages": state.messages})
        return {"messages": result["messages"][len(state.messages) :]}

    def check_iterations(state: AgentState) -> dict:
        """Increment iteration counter."""
        return {"iteration_count": state.iteration_count + 1}

    def fallback_node(state: AgentState) -> dict:
        """Return a fallback message when max iterations are reached."""
        return {
            "messages": [
                AIMessage(
                    content="I've been working on your question but wasn't able to reach a complete answer "
                    f"within {MAX_ITERATIONS} steps. Here's what I found so far — please try rephrasing "
                    "your question or breaking it into smaller parts."
                )
            ]
        }

    def route_decision(state: AgentState) -> str:
        """Route based on query classification."""
        if state.query_type == QueryType.OUT_OF_SCOPE.value:
            return "out_of_scope"
        return "agent"

    def should_continue(state: AgentState) -> str:
        """Check if we've exceeded max iterations."""
        if state.iteration_count >= MAX_ITERATIONS:
            return "fallback"
        return "end"

    builder = StateGraph(AgentState)

    builder.add_node("router", router_node)
    builder.add_node("agent", agent_node)
    builder.add_node("check_iterations", check_iterations)
    builder.add_node("out_of_scope", out_of_scope_node)
    builder.add_node("fallback", fallback_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", route_decision, {"out_of_scope": "out_of_scope", "agent": "check_iterations"})
    builder.add_conditional_edges("check_iterations", should_continue, {"fallback": "fallback", "end": "agent"})
    builder.add_edge("agent", END)
    builder.add_edge("out_of_scope", END)
    builder.add_edge("fallback", END)

    return builder.compile()
