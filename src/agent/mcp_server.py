"""FastMCP server exposing dataset analysis tools."""

import argparse
from typing import Literal, Optional

from mcp.server.fastmcp import FastMCP

from . import tools as dataset_tools


def create_mcp_server() -> FastMCP:
    """Create the FastMCP server with customer-service dataset tools."""
    mcp = FastMCP(
        "Customer Service Data Analyst Tools",
        instructions="Tools for analyzing the Bitext Customer Service dataset.",
    )

    @mcp.tool()
    def list_categories() -> str:
        """List all unique customer service categories in the dataset with row counts."""
        return dataset_tools.list_categories.invoke({})

    @mcp.tool()
    def list_intents(category: Optional[str] = None) -> str:
        """List customer service intents, optionally filtered by category."""
        return dataset_tools.list_intents.invoke({"category": category})

    @mcp.tool()
    def count_rows(category: Optional[str] = None, intent: Optional[str] = None) -> str:
        """Count dataset rows, optionally filtered by category and/or intent."""
        return dataset_tools.count_rows.invoke({"category": category, "intent": intent})

    @mcp.tool()
    def get_examples(
        n: int = 5,
        category: Optional[str] = None,
        intent: Optional[str] = None,
    ) -> str:
        """Return example customer-service interactions filtered by category and/or intent."""
        return dataset_tools.get_examples.invoke({"n": n, "category": category, "intent": intent})

    @mcp.tool()
    def get_distribution(
        group_by: Literal["intent", "category"] = "intent",
        category: Optional[str] = None,
        intent: Optional[str] = None,
    ) -> str:
        """Show counts and percentages grouped by category or intent."""
        return dataset_tools.get_distribution.invoke(
            {"group_by": group_by, "category": category, "intent": intent}
        )

    return mcp


mcp = create_mcp_server()


def parse_args() -> argparse.Namespace:
    """Parse MCP server CLI arguments."""
    parser = argparse.ArgumentParser(description="Run the Customer Service MCP server.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport to use. Use streamable-http for browser inspector clients.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the MCP server."""
    args = parse_args()
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
