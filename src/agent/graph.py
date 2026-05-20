"""LangGraph ReAct agent with query routing."""

import os
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from .profile import DEFAULT_PROFILE_DIR, UserProfileStore, is_profile_question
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
to answer complex questions (e.g., inspect matching intents or categories, then count or \
fetch examples). Always base your answers on actual data from the tools — never make up \
numbers or examples.

Your final response must be a direct final answer to the user's question. Use the latest \
tool result as evidence and do not describe code, functions, or what a tool would do. If \
the tool result already contains the answer, restate the relevant values clearly.\
"""


def _session_id_from_state_or_config(state: AgentState, config: RunnableConfig | None) -> str:
    """Return the active session ID from state, config, or the default."""
    if state.session_id:
        return state.session_id
    configurable: dict[str, Any] = (config or {}).get("configurable", {})
    return str(configurable.get("thread_id") or "default")


def build_graph(checkpointer=None, profile_dir: str | Path = DEFAULT_PROFILE_DIR):
    """Build and compile the agent graph."""
    llm = ChatOpenAI(
        base_url=NEBIUS_BASE_URL,
        api_key=os.environ["NEBIUS_API_KEY"],
        model=AGENT_MODEL,
        temperature=0,
    )
    route = create_router(llm)

    react_agent = create_agent(
        llm,
        tools=ALL_TOOLS,
        system_prompt=AGENT_SYSTEM_PROMPT,
    )
    profile_store = UserProfileStore(profile_dir)

    def profile_node(state: AgentState, config: RunnableConfig | None = None) -> dict:
        """Update or answer from the persistent user profile."""
        last_human = None
        for msg in reversed(state.messages):
            if isinstance(msg, HumanMessage):
                last_human = msg.content
                break
        if not last_human:
            return {"profile_handled": False}

        session_id = _session_id_from_state_or_config(state, config)
        if is_profile_question(last_human):
            return {
                "profile_handled": True,
                "messages": [AIMessage(content=profile_store.describe(session_id))],
            }

        previous_profile = profile_store.load(session_id)
        updated_profile = profile_store.update_from_message(session_id, last_human)
        if updated_profile != previous_profile and "?" not in last_human:
            return {
                "profile_handled": True,
                "messages": [AIMessage(content="I'll remember that.")],
            }
        return {"profile_handled": False}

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
        try:
            result = react_agent.invoke(
                {"messages": state.messages},
                config={"recursion_limit": MAX_ITERATIONS},
            )
        except GraphRecursionError:
            return fallback_node(state)
        return {"messages": result["messages"][len(state.messages) :]}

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

    def profile_decision(state: AgentState) -> str:
        """Skip dataset routing if the profile node already answered."""
        if state.profile_handled:
            return "end"
        return "router"

    builder = StateGraph(AgentState)

    builder.add_node("profile", profile_node)
    builder.add_node("router", router_node)
    builder.add_node("agent", agent_node)
    builder.add_node("out_of_scope", out_of_scope_node)

    builder.add_edge(START, "profile")
    builder.add_conditional_edges("profile", profile_decision, {"end": END, "router": "router"})
    builder.add_conditional_edges("router", route_decision, {"out_of_scope": "out_of_scope", "agent": "agent"})
    builder.add_edge("agent", END)
    builder.add_edge("out_of_scope", END)

    return builder.compile(checkpointer=checkpointer)


def studio_graph():
    """Build the graph entrypoint used by LangGraph Studio."""
    return build_graph()
