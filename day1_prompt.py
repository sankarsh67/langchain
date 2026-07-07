from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

template = ChatPromptTemplate.from_messages([
    ("system", "you are a {role}."),
    ("human", "Summarize this in {n} words : {text}")
])

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature = 0)

chain = template | model

inputs_1 = {
"role": "news editor",
"n": "20",
"text": "LangChain released a major update to its expression language, simplifying how "
"developers chain prompts, models, and parsers together using the pipe operator."
}
result_1 = chain.invoke(inputs_1)
print("Result 1:\n", result_1.content)
print("-" * 50)


inputs_2 = {
"role": "technical writer",
"n": "50",
"text": "LangChain released a major update to its expression language, simplifying how "
"developers chain prompts, models, and parsers together using the pipe operator."
}
result_2 = chain.invoke(inputs_2)
print("Result 2:\n", result_2.content)
