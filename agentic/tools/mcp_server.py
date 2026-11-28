"""FastMCP Server exposing MetroPass Operations, NexusHub RAG Knowledge, and Customer Memory tools."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastmcp import Client, FastMCP

from agentic.tools.metropass_tools import (
    list_metropass_experiences_fn,
    lookup_metropass_user_fn,
    manage_reservation_fn,
    manage_subscription_fn,
    process_refund_request_fn,
)
from agentic.tools.knowledge_tools import search_knowledge_base_fn
from agentic.tools.memory_tools import retrieve_customer_history_fn

mcp = FastMCP(
    name="nexushub-support-mcp",
    instructions=(
        "Model Context Protocol server abstracting MetroPass customer support operations "
        "(metropass.db) and NexusHub Knowledge Base & Ticket Memory (nexushub.db)."
    ),
)


@mcp.tool()
def lookup_metropass_user(user_identifier: str) -> Dict[str, Any]:
    """Look up MetroPass user profile, block status, subscription details, and reservations."""
    return lookup_metropass_user_fn(user_identifier=user_identifier)


@mcp.tool()
def list_metropass_experiences(
    location_filter: Optional[str] = None, include_premium: bool = True
) -> Dict[str, Any]:
    """List available cultural experiences in the MetroPass catalog."""
    return list_metropass_experiences_fn(
        location_filter=location_filter, include_premium=include_premium
    )


@mcp.tool()
def manage_subscription(user_identifier: str, action: str) -> Dict[str, Any]:
    """Inspect or modify a MetroPass subscription (check_status, pause, cancel, reactivate, upgrade_to_premium, downgrade_to_basic)."""
    return manage_subscription_fn(user_identifier=user_identifier, action=action)


@mcp.tool()
def manage_reservation(
    user_identifier: str,
    action: str,
    experience_identifier: Optional[str] = None,
    reservation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """List, reserve, or cancel cultural experience reservations for a MetroPass user."""
    return manage_reservation_fn(
        user_identifier=user_identifier,
        action=action,
        experience_identifier=experience_identifier,
        reservation_id=reservation_id,
    )


@mcp.tool()
def process_refund_request(
    user_identifier: str,
    reason: str,
    reservation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate refund eligibility or log a billing dispute against MetroPass policy."""
    return process_refund_request_fn(
        user_identifier=user_identifier,
        reason=reason,
        reservation_id=reservation_id,
    )


@mcp.tool()
def search_knowledge_base(query: str, top_k: int = 3) -> Dict[str, Any]:
    """Search the NexusHub MetroPass Knowledge Base and return top articles with confidence score."""
    return search_knowledge_base_fn(query=query, top_k=top_k)


@mcp.tool()
def retrieve_customer_history(user_identifier: str) -> Dict[str, Any]:
    """Retrieve historical NexusHub support interactions for a returning customer."""
    return retrieve_customer_history_fn(user_identifier=user_identifier)


async def list_mcp_tool_names_async() -> List[str]:
    """Connect to the FastMCP server in-process and return registered MCP tool names."""
    async with Client(mcp) as client:
        tools = await client.list_tools()
        return [t.name for t in tools]


async def call_mcp_tool_async(tool_name: str, arguments: Dict[str, Any]) -> Any:
    """Invoke a tool over the FastMCP client protocol and return structured data."""
    async with Client(mcp) as client:
        result = await client.call_tool(tool_name, arguments)
        if hasattr(result, "structured_content") and result.structured_content is not None:
            return result.structured_content
        if hasattr(result, "data") and result.data is not None:
            return result.data
        return result


if __name__ == "__main__":
    mcp.run()
