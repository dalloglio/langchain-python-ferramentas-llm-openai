from docling.document_converter import DocumentConverter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain.globals import set_debug

set_debug(True)

# source_file = "Regulamento_Unidas_Sempre.pdf"
# target_file = "Regulamento_Unidas_Sempre.txt"

# converter = DocumentConverter()
# doc = converter.convert(source_file).document
# doc_text = doc.export_to_text()
# with open(target_file, "w", encoding="utf8") as f:
#     f.write(doc_text)

llm = ChatOpenAI(model="gpt-5-nano")

loader = TextLoader(file_path="Regulamento_Unidas_Sempre.txt", encoding="utf8")
documents = loader.load()

splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
texts = splitter.split_documents(documents=documents)

embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(documents=texts, embedding=embeddings)

qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())

query = "O que é o programa fidelidade unidas sempre?"
result = qa_chain.invoke({"query": query})
print(result)
