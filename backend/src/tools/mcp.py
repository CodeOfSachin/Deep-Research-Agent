from langchain_mcp_adapters.client import MultiServerMCPClient

from src.utils.helpers import get_current_dir

_client = None

mcp_config = {
    "filesystem": {
        "command": "npx",
        "args": [
            "-y",  
            "@modelcontextprotocol/server-filesystem",
            str(get_current_dir().parent / "files")  
        ],
        "transport": "stdio"  # Communication via stdin/stdout
    }
}

def get_mcp_client():
    """Get or initialize MCP client lazily to avoid issues with LangGraph Platform."""
    global _client
    if _client is None:
        _client = MultiServerMCPClient(mcp_config)
    return _client