import streamlit as st
from chatbot.knowledge_engine import KnowledgeEngine


st.title("AI Customer Support Chatbot")

# Cache the knowledge engine so it loads only once
@st.cache_resource
def load_kb():
    return KnowledgeEngine("data/customer_support.csv")

kb = load_kb()

# Chat memory
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User input
user_input = st.chat_input("Ask your question")

if user_input:

    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.write(user_input)

    answer = kb.get_answer(user_input)

    st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.chat_message("assistant"):
        st.write(answer)