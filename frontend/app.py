import streamlit as st


DEMO_RESPONSE = (
    "This is a demo response. The research backend isn’t connected yet, "
    "so I can’t research that message right now."
)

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

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Write a message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append(
        {"role": "assistant", "content": DEMO_RESPONSE}
    )
    st.rerun()
