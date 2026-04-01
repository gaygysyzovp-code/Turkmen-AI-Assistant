import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

# .env faýlyndan tokeni okaýarys
load_dotenv()
token = os.getenv("GITHUB_TOKEN")

# 1. Modeli sazlamak
model = ChatOpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=token,
    model="gpt-4o-mini"
)

# 2. Ýörite Prompt (Görkezme)
prompt = ChatPromptTemplate.from_messages([
    ("system", "Sen akylly türkmen AI kömekçisi. Ulanyjy bilen dostlukly gürleş."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

# 3. Zynjyry döretmek (Döwrebap usul)
chain = prompt | model

# 4. Ýat (Memory) üçin ammar
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# 5. Ýat bilen zynjyry birleşdirmek
with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

def start():
    print("--- Türkmen AI Kömekçisi (Döwrebap wersiýa) ---")
    print("(Çykmak üçin 'exit' ýazyň)\n")
    
    session_id = "user_1" # Bu islendik at bolup biler
    
    while True:
        user_in = input("Siz: ")
        if user_in.lower() in ["exit", "quit", "bolluk"]:
            break
        
        # Jogaby almak
        config = {"configurable": {"session_id": session_id}}
        response = with_history.invoke({"input": user_in}, config=config)
        
        print(f"AI: {response.content}")

if __name__ == "__main__":
    start()