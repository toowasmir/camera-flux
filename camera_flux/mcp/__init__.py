"""Zero-dependency local stdio MCP server for camera-flux.

Run with ``python -m camera_flux.mcp`` (see ``docs/ARCHITECTURE.md``).  The
transport and JSON-RPC framing use only the Python standard library; heavy
pipeline modules are imported lazily inside individual tool handlers.
"""

from __future__ import annotations

SERVER_NAME = "camera-flux"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")

__all__ = ["SERVER_NAME", "SUPPORTED_PROTOCOL_VERSIONS"]
