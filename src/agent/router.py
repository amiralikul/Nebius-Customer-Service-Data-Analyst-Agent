"""Query router: classifies user queries before the agent processes them."""

from enum import Enum
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class QueryType(str, Enum):
    STRUCTURED = "structured"
    UNSTRUCTURED = "unstructured"
    OUT_OF_SCOPE = "out_of_scope"


class RouteDecision(BaseModel):
    """Classification of a user query."""

    query_type: QueryType = Field(
        description="The type of query: 'structured' for data-driven questions, "
        "'unstructured' for open-ended summarization, 'out_of_scope' for unrelated questions.",
    )
    reasoning: str = Field(
        description="Brief explanation of why this classification was chosen.",
    )


ROUTER_SYSTEM_PROMPT = """\
You are a query classifier for a customer service dataset analysis agent.

The dataset contains customer service interactions with columns: flags, instruction, category, intent, response.
Categories include: ACCOUNT, ORDER, REFUND, INVOICE, CONTACT, PAYMENT, FEEDBACK, DELIVERY, SHIPPING, SUBSCRIPTION, CANCEL.

Classify each user query into exactly one of:

- **structured**: Questions with concrete, data-driven answers — counts, lists, examples, distributions, filtering.
  Examples: "How many refund requests?", "What categories exist?", "Show 3 examples from SHIPPING."

- **unstructured**: Open-ended questions requiring summarization or qualitative analysis of the data.
  Examples: "Summarize the FEEDBACK category", "How do agents respond to complaints?"

- **out_of_scope**: Questions unrelated to the customer service dataset.
  Examples: "Who won the Champions League?", "Write me a poem."

If a query could involve the dataset, classify it as structured or unstructured — not out_of_scope.\
"""


def create_router(llm: ChatOpenAI) -> callable:
    """Create a router function that classifies queries."""
    structured_llm = llm.with_structured_output(RouteDecision)

    def route(query: str) -> RouteDecision:
        """Classify a user query."""
        messages = [
            SystemMessage(content=ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=query),
        ]
        return structured_llm.invoke(messages)

    return route
