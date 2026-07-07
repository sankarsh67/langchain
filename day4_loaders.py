from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader

text_loader = TextLoader("sample_docs/notes.txt",encoding="utf-8")
text_docs = text_loader.load()
print(f"Text file produced {len(text_docs)} Documents(s)")
print(text_docs[0].page_content[:200])
print(text_docs[0].metadata)
print("-" * 50)


pdf_loader = PyPDFLoader("sample_docs/LangChain_Day5_Day6_StudyGuide.pdf")
pdf_docs = pdf_loader.load()
print(f"pdf file produced {len(pdf_docs)} Documents(s)")
print(pdf_docs[0].page_content[:200])
print(pdf_docs[0].metadata)
print("-" * 50)


dir_loader = DirectoryLoader("sample_docs",
                             glob = "**/*.txt",
                             loader_cls=TextLoader,
                             loader_kwargs={"encoding":"utf-8"})
dir_docs = dir_loader.load()

print(f"DirectorLoader found {len(dir_docs)} .txt Document(s)")

all_docs = text_docs + pdf_docs + dir_docs

print(f"Total combined Documents: {len(all_docs)}")