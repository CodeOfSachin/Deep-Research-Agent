from langchain.chat_models import init_chat_model
from src.core.config import OPENAI_CHAT_MODEL

scope_model = init_chat_model(
    model=OPENAI_CHAT_MODEL,
    temperature=0.0
)