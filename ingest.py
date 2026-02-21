import os

from langchain_classic.indexes import SQLRecordManager,index
from langchain_community.document_loaders import UnstructuredPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Пути
DATA_PATH = "./docs"          # Положите сюда PDF и TXT
DB_FAISS_PATH = "vector_db"
RECORD_MANAGER_DB = "sqlite:///record_manager.sql"

def get_loader(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return UnstructuredPDFLoader(file_path, strategy="auto", languages=["rus", "eng"])
    return TextLoader(file_path, encoding="utf-8")

def run_indexing():
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"Создайте папку {DATA_PATH} и положите туда файлы.")
        return

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    # Инициализация или загрузка FAISS
    if os.path.exists(DB_FAISS_PATH):
        vectorstore = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    else:
        # Создаем пустой индекс (нужен начальный фиктивный документ)
        vectorstore = FAISS.from_texts(["init"], embeddings)

    # Настройка менеджера записей для борьбы с дублями
    record_manager = SQLRecordManager("faiss/my_docs", db_url=RECORD_MANAGER_DB)
    record_manager.create_schema()

    # Загрузка и разбиение
    all_docs = []
    for file in os.listdir(DATA_PATH):
        loader = get_loader(os.path.join(DATA_PATH, file))
        all_docs.extend(loader.load())

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    split_docs = text_splitter.split_documents(all_docs)

    result = index(
        split_docs,
        record_manager,
        vectorstore,
        cleanup="incremental",
        source_id_key="source"
    )

    vectorstore.save_local(DB_FAISS_PATH)
    print(f"Индексация завершена: {result}")

if __name__ == "__main__":
    run_indexing()