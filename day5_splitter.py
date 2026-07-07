# from langchain_text_splitters import RecursiveCharacterTextSplitter
# splitter = RecursiveCharacterTextSplitter(
# chunk_size=200,
# chunk_overlap=20,
# )
# text =( "LangChain is a framework for building LLM applications. It provides prompt templates, "
# "chains, memory, document loaders, and integrations with vector databases. " 
# "This makes it easier to build chatbots and RAG systems without reinventing common patterns." )
# chunks = splitter.split_text(text)
# for i, chunk in enumerate(chunks):
#     print(f"--- Chunk {i} (length {len(chunk)}) ---")
#     print(chunk)

from langchain_community.document_loaders import TextLoader,PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

pdf_docs = PyPDFLoader("sample_docs/LangChain_Day5_Day6_StudyGuide.pdf").load()

txt_docs = TextLoader("sample_docs/notes.txt",encoding="utf-8").load()

all_docs = pdf_docs + txt_docs

print(f"Loaded {len(all_docs)} docunment(s) before splitting")
print("="*50)

settings_to_try = [
    {"chunk_size":100,"chunk_overlap":0},
    {"chunk_size":300,"chunk_overlap":30},
    {"chunk_size":800,"chunk_overlap":100},
]
for settings in (settings_to_try):
    splitter = RecursiveCharacterTextSplitter(chunk_size =settings["chunk_size"],chunk_overlap=settings["chunk_overlap"])
    
    chunks = splitter.split_documents(all_docs)
    
    cs = settings["chunk_size"]
    co = settings["chunk_overlap"]
    print(f"chunk size {cs} , chunk overlap {co} with {len(all_docs)} chunks")
    print("first chunk preview:", chunks[0].page_content[:120])
    print("first chunk metadata:",chunks[0].metadata)
    print("-"*50)