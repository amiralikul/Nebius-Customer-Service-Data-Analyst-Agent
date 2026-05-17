"""Agent tools for querying the Bitext Customer Service dataset."""

import os
from typing import Literal, Optional

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from .data import df

NEBIUS_BASE_URL = "https://api.studio.nebius.com/v1/"
SUMMARIZATION_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
MAX_SUMMARY_SAMPLE_ROWS = 60


class ListCategoriesInput(BaseModel):
    """Input for list_categories — no parameters needed."""


class ListIntentsInput(BaseModel):
    """Input for list_intents."""

    category: Optional[str] = Field(
        default=None,
        description="If provided, only return intents belonging to this category (e.g. 'ORDER', 'REFUND').",
    )


class FilterDataInput(BaseModel):
    """Input for filter_data."""

    category: Optional[str] = Field(
        default=None,
        description="Filter rows to this category (e.g. 'ACCOUNT', 'SHIPPING').",
    )
    intent: Optional[str] = Field(
        default=None,
        description="Filter rows to this intent (e.g. 'get_refund', 'cancel_order').",
    )


class CountRowsInput(BaseModel):
    """Input for count_rows."""

    category: Optional[str] = Field(
        default=None,
        description="Count only rows in this category.",
    )
    intent: Optional[str] = Field(
        default=None,
        description="Count only rows with this intent.",
    )


class GetExamplesInput(BaseModel):
    """Input for get_examples."""

    n: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of example rows to return (1-20).",
    )
    category: Optional[str] = Field(
        default=None,
        description="Only show examples from this category.",
    )
    intent: Optional[str] = Field(
        default=None,
        description="Only show examples with this intent.",
    )


class GetDistributionInput(BaseModel):
    """Input for get_distribution."""

    group_by: Literal["intent", "category"] = Field(
        default="intent",
        description="Column to group by: 'intent' or 'category'.",
    )
    category: Optional[str] = Field(
        default=None,
        description="If provided, only compute distribution within this category.",
    )
    intent: Optional[str] = Field(
        default=None,
        description="If provided, only compute distribution within this intent.",
    )


class SummarizeDataInput(BaseModel):
    """Input for summarize_data."""

    category: Optional[str] = Field(
        default=None,
        description="Summarize rows from this category.",
    )
    intent: Optional[str] = Field(
        default=None,
        description="Summarize rows with this intent.",
    )
    focus: Optional[str] = Field(
        default=None,
        description="Specific aspect to focus the summary on (e.g. 'how agents respond', 'common complaints').",
    )


def _apply_filters(category: Optional[str] = None, intent: Optional[str] = None):
    """Return a filtered view of the dataset."""
    filtered = df
    if category:
        filtered = filtered[filtered["category"].str.upper() == category.upper()]
    if intent:
        filtered = filtered[filtered["intent"].str.lower() == intent.lower()]
    return filtered


@tool("list_categories", args_schema=ListCategoriesInput)
def list_categories() -> str:
    """List all unique customer service categories in the dataset with their row counts."""
    counts = df["category"].value_counts().to_dict()
    lines = [f"  {cat}: {count} rows" for cat, count in counts.items()]
    return f"Categories ({len(counts)}):\n" + "\n".join(lines)


@tool("list_intents", args_schema=ListIntentsInput)
def list_intents(category: Optional[str] = None) -> str:
    """List all unique intents in the dataset, optionally filtered by category. Shows intent names and row counts."""
    filtered = _apply_filters(category=category)
    if filtered.empty:
        return f"No data found for category '{category}'."
    counts = filtered["intent"].value_counts().to_dict()
    header = f"Intents in {category.upper()}" if category else "All intents"
    lines = [f"  {intent}: {count} rows" for intent, count in counts.items()]
    return f"{header} ({len(counts)}):\n" + "\n".join(lines)


@tool("filter_data", args_schema=FilterDataInput)
def filter_data(
    category: Optional[str] = None, intent: Optional[str] = None
) -> str:
    """Filter the dataset by category and/or intent. Returns the row count and a preview of the first 3 rows."""
    filtered = _apply_filters(category=category, intent=intent)
    if filtered.empty:
        return f"No rows found for category={category}, intent={intent}."
    preview = filtered.head(3)[["instruction", "category", "intent", "response"]].to_string(index=False)
    filters = []
    if category:
        filters.append(f"category={category.upper()}")
    if intent:
        filters.append(f"intent={intent.lower()}")
    filter_desc = ", ".join(filters) if filters else "no filters"
    return f"Filtered ({filter_desc}): {len(filtered)} rows\n\nPreview:\n{preview}"


@tool("count_rows", args_schema=CountRowsInput)
def count_rows(
    category: Optional[str] = None, intent: Optional[str] = None
) -> str:
    """Count the number of rows in the dataset, optionally filtered by category and/or intent."""
    filtered = _apply_filters(category=category, intent=intent)
    filters = []
    if category:
        filters.append(f"category={category.upper()}")
    if intent:
        filters.append(f"intent={intent.lower()}")
    filter_desc = ", ".join(filters) if filters else "entire dataset"
    return f"Row count ({filter_desc}): {len(filtered)}"


@tool("get_examples", args_schema=GetExamplesInput)
def get_examples(
    n: int = 5,
    category: Optional[str] = None,
    intent: Optional[str] = None,
) -> str:
    """Return N random example rows from the dataset, optionally filtered by category and/or intent. Shows the customer instruction and agent response."""
    filtered = _apply_filters(category=category, intent=intent)
    if filtered.empty:
        return f"No rows found for category={category}, intent={intent}."
    n = min(n, 20, len(filtered))
    samples = filtered.sample(n=n)[["instruction", "category", "intent", "response"]]
    lines = []
    for i, (_, row) in enumerate(samples.iterrows(), 1):
        lines.append(
            f"Example {i}:\n"
            f"  Category: {row['category']}\n"
            f"  Intent: {row['intent']}\n"
            f"  Customer: {row['instruction']}\n"
            f"  Agent: {row['response']}\n"
        )
    return "\n".join(lines)


@tool("get_distribution", args_schema=GetDistributionInput)
def get_distribution(
    group_by: str = "intent",
    category: Optional[str] = None,
    intent: Optional[str] = None,
) -> str:
    """Show the distribution (counts and percentages) of a column in the dataset. Useful for understanding how data is spread across intents or categories."""
    filtered = _apply_filters(category=category, intent=intent)
    if filtered.empty:
        return "No data found for the given filters."
    if group_by not in ("intent", "category"):
        return "group_by must be 'intent' or 'category'."
    counts = filtered[group_by].value_counts()
    total = counts.sum()
    lines = [
        f"  {val}: {cnt} ({cnt / total * 100:.1f}%)"
        for val, cnt in counts.items()
    ]
    header_parts = []
    if category:
        header_parts.append(f"category={category.upper()}")
    if intent:
        header_parts.append(f"intent={intent.lower()}")
    scope = ", ".join(header_parts) if header_parts else "entire dataset"
    return f"Distribution of '{group_by}' ({scope}, total={total}):\n" + "\n".join(lines)


@tool("summarize_data", args_schema=SummarizeDataInput)
def summarize_data(
    category: Optional[str] = None,
    intent: Optional[str] = None,
    focus: Optional[str] = None,
) -> str:
    """Summarize a subset of the dataset using an LLM. Sends all matching rows to a language model for analysis. Use for open-ended questions like 'summarize the FEEDBACK category' or 'how do agents respond to complaints'."""
    filtered = _apply_filters(category=category, intent=intent)
    if filtered.empty:
        return f"No rows found for category={category}, intent={intent}."

    total_rows = len(filtered)
    if total_rows > MAX_SUMMARY_SAMPLE_ROWS:
        summary_rows = filtered.sample(n=MAX_SUMMARY_SAMPLE_ROWS, random_state=7)
        sample_note = (
            f" This is a deterministic sample of {MAX_SUMMARY_SAMPLE_ROWS} rows "
            f"from {total_rows} matching rows, used to keep the LLM prompt bounded."
        )
    else:
        summary_rows = filtered
        sample_note = f" This includes all {total_rows} matching rows."

    rows_text = []
    for _, row in summary_rows.iterrows():
        rows_text.append(f"Customer: {row['instruction']}\nAgent: {row['response']}")
    all_rows = "\n---\n".join(rows_text)

    focus_instruction = ""
    if focus:
        focus_instruction = f" Focus specifically on: {focus}."

    prompt = (
        f"Below are {len(summary_rows)} customer service interactions"
        f"{f' from the {category.upper()} category' if category else ''}"
        f"{f' with intent {intent.lower()}' if intent else ''}.\n\n"
        f"The full filtered dataset contains {total_rows} rows.{sample_note}\n\n"
        f"Provide a concise but thorough summary of these interactions.{focus_instruction}\n"
        f"Include: common themes, typical customer concerns, how agents typically respond, "
        f"and any notable patterns.\n\n"
        f"{all_rows}"
    )

    llm = ChatOpenAI(
        base_url=NEBIUS_BASE_URL,
        api_key=os.environ["NEBIUS_API_KEY"],
        model=SUMMARIZATION_MODEL,
        temperature=0.3,
    )
    response = llm.invoke(prompt)
    if total_rows > len(summary_rows):
        return f"Summary ({total_rows} rows, sampled {len(summary_rows)} rows):\n{response.content}"
    return f"Summary ({total_rows} rows):\n{response.content}"


ALL_TOOLS = [
    list_categories,
    list_intents,
    filter_data,
    count_rows,
    get_examples,
    get_distribution,
    summarize_data,
]
