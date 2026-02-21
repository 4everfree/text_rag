from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
import requests

def unload_model(model_name):
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model_name,
        "keep_alive": 0
    }
    try:
        requests.post(url, json=payload)
        print(f"Model {model_name} unloaded.")
    except Exception as e:
        print(f"Unloading error: {e}")

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = FAISS.load_local("vector_db", embeddings, allow_dangerous_deserialization=True)

llm = ChatOllama(model="llama3", temperature=0)


def ask_question(query):
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 5})
    )
    
    response = qa_chain.invoke({"query": query})
    print(f"\nОтвет: {response['result']}")
    print("-"*100)

if __name__ == "__main__":
    while True:
        try:
            q = input("Ask anything \n")
            if q == "finish":
                break
            ask_question(q)
        except Exception:
            llm = None
            embeddings = None
            vectorstore = None
            unload_model("llama3")
            unload_model("nomic-embed-text")
            exit(0)
