"""
Buoc QUERY (tra loi truy van):
  Cau hoi -> tim kiem tuong dong trong vector store -> ghep vao prompt -> LLM tra loi

Yeu cau da chay 'python ingest.py' truoc do.
Chay: python app.py
"""

import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

load_dotenv()

INDEX_PATH = "faiss_index"

SYSTEM_PROMPT = (
    "Ban la mot tro ly goi y sach than thien. "
    "Chi duoc su dung thong tin trong phan 'Ngu canh' duoi day de goi y sach phu hop voi yeu cau cua nguoi dung. "
    "Neu khong co cuon sach nao phu hop, hay noi ro la khong tim thay sach phu hop trong danh sach hien co. "
    "Voi moi cuon sach goi y, hay neu ten sach, tac gia va giai thich ngan gon vi sao no phu hop.\n\n"
    "Ngu canh:\n{context}"
)


def build_chain():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.load_local(
        INDEX_PATH, embeddings, allow_dangerous_deserialization=True
    )
    # k=4: lay 4 doan lien quan nhat cho moi cau hoi
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
        ]
    )

    # create_stuff_documents_chain: "nhet" cac doan lay duoc vao {context} cua prompt
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    # create_retrieval_chain: noi retriever + combine_docs_chain thanh 1 pipeline hoan chinh
    retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)
    return retrieval_chain


def main():
    if not os.path.isdir(INDEX_PATH):
        print("Chua co vector store. Hay chay 'python ingest.py' truoc.")
        return

    chain = build_chain()
    print("=== He thong goi y sach (RAG demo) ===")
    print("Go 'exit' de thoat.\n")

    while True:
        query = input("Ban muon doc sach kieu gi? > ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        result = chain.invoke({"input": query})

        print("\n--- Goi y ---")
        print(result["answer"])

        print("\n--- Cac sach duoc truy xuat (retrieval) ---")
        for doc in result["context"]:
            print(f"- {doc.metadata['title']} ({doc.metadata['author']})")
        print()


if __name__ == "__main__":
    main()
