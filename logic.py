import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

# .env faýlyndan tokeni okaýarys
load_dotenv()
token = os.getenv("GITHUB_TOKEN")

def get_ai_chain():
    # 1. Modeli sazlamak
    model = ChatOpenAI(
        base_url="https://models.inference.ai.azure.com",
        api_key=token,
        model="gpt-4o-mini"
    )

    # 2. Ýörite Prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Sen akylly türkmen AI kömekçisi. Ulanyjy bilen dostlukly gürleş."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])

    # 3. Zynjyry döretmek
    chain = prompt | model
    return chain

# Ýat üçin funksiýa (Streamlit-de session_state bilen utgaşar)
def create_final_chain(chain, history_factory):
    return RunnableWithMessageHistory(
        chain,
        history_factory,
        input_messages_key="input",
        history_messages_key="history",
    )