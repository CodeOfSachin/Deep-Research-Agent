from langchain.chat_models import init_chat_model
from src.core.config import OPENAI_CHAT_MODEL, MAX_TOKENS

scope_model = init_chat_model(
    model=OPENAI_CHAT_MODEL,
    # temperature=0,
)

researcher_model = init_chat_model(
    model=OPENAI_CHAT_MODEL
)

summarization_model = init_chat_model(
    model=OPENAI_CHAT_MODEL
)

compress_model = init_chat_model(
    model=OPENAI_CHAT_MODEL,
    max_tokens=MAX_TOKENS
)

supervisor_model = init_chat_model(
    model=OPENAI_CHAT_MODEL
)

writer_model = init_chat_model(
    model=OPENAI_CHAT_MODEL,
    max_tokens=MAX_TOKENS
)