## FAISS
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

vectorstore = FAISS.from_documents(
    documents,
    embeddings
)

results = vectorstore.similarity_search(
    "What is self attention?",
    k=4
)

#################################################################################################

##Chroma
from langchain_chroma import Chroma

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings
)

###############################################################################################
## Redis 
from langchain_redis import RedisVectorStore

vector_store = RedisVectorStore.from_documents(
    documents,
    embeddings,
    redis_url="redis://localhost:6379",
    index_name="research_papers"
)
