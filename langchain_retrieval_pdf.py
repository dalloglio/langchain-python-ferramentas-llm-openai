from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain.globals import set_debug

set_debug(True)

llm = ChatOpenAI(model="gpt-5-nano")

loader = PyPDFLoader("Regulamento_Unidas_Sempre.pdf")
documents = loader.load()

splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
texts = splitter.split_documents(documents=documents)

embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(documents=texts, embedding=embeddings)

qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())

query = "O que é o programa fidelidade unidas sempre?"
result = qa_chain.invoke({"query": query})
print(result)
