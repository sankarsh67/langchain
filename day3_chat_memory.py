from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

prompt = ChatPromptTemplate.from_messages([
    ("system","You are a helpful, friendly assistant. Keep concise."),
    (MessagesPlaceholder(variable_name="history")),
    ("human","{question}")
])

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash",temperature=0)
parser= StrOutputParser()

chain = prompt | model | parser

store={}

def get_session_history(session_id:str):
    if session_id not in store:
        store[session_id]= InMemoryChatMessageHistory()
    return store[session_id]

chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)

config = {"configurable":{"session_id":"terminal-session-1"}}

print("Chatbot ready, Type exit to quit.\n")

while True:
    user_input = input('you: ')
    if user_input.strip().lower() == 'exit':
        print("Goodbye")
        break
    response=chain_with_history.invoke({"question":user_input},config=config)
    print("bot: ",response)