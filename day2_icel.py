from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a concise {subject} tutor."),
    ("human", "{question}")
])
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash",temperature = 0)
parser= StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({
    "subject": "SQL","question":"what does a window function do?"
})

print(result)

result2 = chain.invoke({"subject": "SQL", "question": "What is a CTE?"})
print(result2)
# 2. stream() — get the response token-by-token as it's generated
for chunk in chain.stream({"subject": "SQL", "question": "What is a CTE?"}):
    print(chunk, end="", flush=True)