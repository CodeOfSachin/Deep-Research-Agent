import os
from uuid import uuid4

import streamlit as st
import requests


API_URL = os.getenv("DEEP_RESEARCH_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Deep Research", page_icon="💬", layout="centered")

st.markdown(
    """
    <style>
      .block-container {
        max-width: 760px;
        padding-top: 2.25rem;
        padding-bottom: 6rem;
      }
      h1 {
        font-size: 1.55rem !important;
        font-weight: 600 !important;
        text-align: center;
        margin-bottom: 2rem !important;
      }
      [data-testid="stChatInput"] {
        max-width: 760px;
        margin-left: auto;
        margin-right: auto;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Deep Research")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid4())

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Write a message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = {"query": prompt, "thread_id": st.session_state.thread_id}

    with st.chat_message("assistant"):
        with st.spinner("Researching..."):
            try:
                response = requests.post(
                    f"{API_URL}/research/",
                    json=payload,
                    timeout=(5, 600),
                )
                response.raise_for_status()
                data = response.json()
                answer = data["answer"]
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )
            except requests.exceptions.RequestException:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": (
                            "I couldn’t reach the research backend. Check that it’s "
                            f"running at `{API_URL}` and try again."
                        ),
                    }
                )
            except (KeyError, ValueError, TypeError):
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": "The backend returned a response I couldn’t read.",
                    }
                )
    st.rerun()
