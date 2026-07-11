"""
Buoc INGEST (chuan bi du lieu):
  CSV -> Document -> Embedding -> Vector store (FAISS)

Chi can chay 1 lan (hoac moi khi du lieu sach thay doi).
Chay: python ingest.py
"""

import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

DATA_PATH = "data/books.csv"
INDEX_PATH = "faiss_index"


def load_books_as_documents(csv_path: str) -> list[Document]:
    """Doc file CSV va chuyen moi dong thanh 1 Document de dua vao vector store."""
    df = pd.read_csv(csv_path)
    documents = []
    for _, row in df.iterrows():
        # Noi cac truong lai thanh 1 doan text - day la phan LLM se "doc" sau nay
        content = (
            f"Ten sach: {row['title']}\n"
            f"Tac gia: {row['author']}\n"
            f"The loai: {row['genre']}\n"
            f"Mo ta: {row['description']}"
        )
        metadata = {
            "title": row["title"],
            "author": row["author"],
            "genre": row["genre"],
        }
        documents.append(Document(page_content=content, metadata=metadata))
    return documents


def main():
    print("Dang doc du lieu sach...")
    documents = load_books_as_documents(DATA_PATH)
    print(f"Da doc {len(documents)} cuon sach.")

    print("Dang tao embeddings va vector store (FAISS)...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(documents, embeddings)

    vectorstore.save_local(INDEX_PATH)
    print(f"Da luu vector store vao thu muc '{INDEX_PATH}/'.")
    print("Xong! Gio chay 'python app.py' de thu hoi thoai.")


if __name__ == "__main__":
    main()
