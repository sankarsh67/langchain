# from langchain_google_genai import GoogleGenerativeAIEmbeddings
# from dotenv import load_dotenv
# load_dotenv()
# embeddings_model = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
# vector = embeddings_model.embed_query("What is a primary key?")
# print(len(vector)) # 768 -- the fixed length of every embedding from this model
# print(vector[:5])

from langchain_community.document_loaders import TextLoader,PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

pdf_docs = PyPDFLoader("sample_docs/LangChain_Day5_Day6_StudyGuide.pdf").load()
txt_docs = TextLoader("sample_docs/notes.txt",encoding="utf-8").load()
all_docs = pdf_docs + txt_docs

spitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
chunks = spitter.split_documents(all_docs)
print(f"Split into {len(chunks)} chunks")

embeddings_models = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings_models,
    persist_directory="chroma_db"
)

print("Vector store built and persisted to ./chroma_db")

query = "what is langchain used for ?"
results = vectorstore.similarity_search(query,k=3)

print(f"\nTop {len(results)} results for query: {query}")
for i, doc in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print("Content:", doc.page_content[:200])
    print("Metadata:", doc.metadata)