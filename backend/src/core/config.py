import os
from dotenv import load_dotenv

print(f"ENV FILE LOADED: {load_dotenv()}")

# Environment Configuration
OPENAI_CHAT_MODEL = os.environ["OPENAI_CHAT_MODEL"]

# CONFIGURATION CONSTANTS
# Research Agent Configuration
MAX_RESEARCHER_ITERATIONS = 6
MAX_CONCURRENT_RESEARCHERS = 3

# Resource Limits
MAX_TOKENS = 32000

# Tool Execution Configuration
MAX_TOOL_ITERATIONS = 12
MAX_SEARCH_CALLS = 5