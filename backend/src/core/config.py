import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_CHAT_MODEL = os.environ["OPENAI_CHAT_MODEL"]

MAX_RESEARCHER_ITERATIONS = 6
MAX_CONCURRENT_RESEARCHERS = 3
MAX_TOKENS = 32000