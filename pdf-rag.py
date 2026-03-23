### 1. ingest pdf file
# 2. extract text from pdf files and split into small chunks
# 3. send the chunk to the embedding model
# 4. save the embedding to a vector database
# 5. perform similarity search on the vector database to find similar documents
# 6. retrieve the similar document and present them to the user
### run pip install -r requirements.txt to install the required packages

from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.document_loaders import OnlinePDFLoader


doc_path = r"C:\Users\user\Desktop\ollama_lab\a_book_for_testing.pdf"
model = "gemma3:12b"

#local pdf file uploads
if doc_path:
    loader = UnstructuredPDFLoader(file_path = doc_path)
    data = loader.load()
    print("done loading....")
else:
    print("upload a pdf file")

print(len(data))
#preview first page
content = data[0].page_content
#print(content[:100])


#=====extract text from pdf files and split into small chunks=====

from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1200, chunk_overlap = 300)
chunks = text_splitter.split_documents(data)
print("done splitting...")

#print(f"Number of chunks: {len(chunks)}")
#print(f"Example chunk: {chunks[0]}")

# ========== add to vector database ==========
import ollama

vector_db = Chroma.from_documents(
    documents = chunks,
    embedding = OllamaEmbeddings(model = "nomic-embed-text"),
    collection_name = "simple-rag",
)
print("done adding to vector database......")

#======= retrieval ========
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

#set up our model to use
llm = ChatOllama(model = model)
#a simple technique to generate multiple question from a single question and then retrieve document
#based on those questions, getting the best of both worlds.
QUERY_PROMPT = PromptTemplate(
    input_variables = ["question"],
    template = """You are an AI language model assistant, your task is to generate five
    different versions of the given user question to retrieve relevant documents from
    a vector database. by generating multiple perspectives on the user question, your
    goal is to help the user overcome some of the limitation of the distance_based
    similarity search. provide these alternative question separated by newlines.
    original question: {question}
""",
)

retriever = MultiQueryRetriever.from_llm(
    vector_db.as_retriever(), llm, prompt = QUERY_PROMPT
)

#RAG prompt
template = """Answer the question based only on the following context:
{context}
Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

res = chain.invoke(input = ("what are the main point of the document?(give me three points)"))
print(res)