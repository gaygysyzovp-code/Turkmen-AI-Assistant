import streamlit as st
from langchain_community.chat_message_histories import ChatMessageHistory
from logic import get_ai_chain, create_final_chain

st.set_page_config(page_title="Türkmen AI", page_icon="🤖")
st.title("Türkmen AI-Assistant")

if "chain" not in st.session_state:
    base_chain = get_ai_chain()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = ChatMessageHistory()
    
    st.session_state.chain = create_final_chain(
        base_chain, 
        lambda session_id: st.session_state.chat_history
    )

for message in st.session_state.chat_history.messages:
    role = "user" if message.type == "human" else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)

if user_input := st.chat_input("Prompt ýazyň..."):
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        config = {"configurable": {"session_id": "any_id"}}
        response = st.session_state.chain.invoke({"input": user_input}, config=config)
        st.markdown(response.content)