# RAG Book Recommender (demo nhỏ để học RAG + LangChain)

Một hệ thống gợi ý sách rất đơn giản: bạn mô tả gu đọc sách của mình,
hệ thống tìm những cuốn sách liên quan nhất trong dữ liệu, rồi nhờ LLM
viết lời gợi ý kèm lý do.

## Cấu trúc project

```
rag-book-recommender/
├── data/
│   └── books.csv       # dữ liệu nguồn: 15 cuốn sách (tên, tác giả, thể loại, mô tả)
├── requirements.txt     # danh sách thư viện cần cài
├── .env.example          # mẫu file chứa API key
├── ingest.py             # BƯỚC 1: đọc dữ liệu -> tạo embedding -> lưu vector store
├── app.py                # BƯỚC 2: nhận câu hỏi -> truy xuất -> hỏi LLM -> trả lời
└── README.md
```

## Chuẩn bị (chỉ làm 1 lần)

1. Cài Python 3.10+ nếu chưa có.
2. Mở terminal tại thư mục `rag-book-recommender/`, tạo môi trường ảo:

   ```bash
   python3 -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

3. Cài thư viện:

   ```bash
   pip install -r requirements.txt
   ```

4. Lấy API key của OpenAI tại https://platform.openai.com/api-keys,
   rồi copy file mẫu và điền key vào:

   ```bash
   cp .env.example .env
   # mở file .env, thay your_api_key_here bằng key thật của bạn
   ```

## Chạy thử

**Bước 1 — Ingest** (biến CSV thành vector store, chỉ cần chạy lại khi đổi dữ liệu):

```bash
python ingest.py
```

Lệnh này sẽ tạo ra thư mục `faiss_index/` chứa vector store trên đĩa.

**Bước 2 — Query** (hỏi và nhận gợi ý):

```bash
python app.py
```

Thử gõ:
- `Tôi thích truyện trinh thám có yếu tố suy luận logic`
- `Gợi ý sách giúp tôi hiểu về tâm lý con người`
- `Tôi muốn đọc gì đó về lịch sử Việt Nam` (thử xem hệ thống trả lời sao khi không có sách phù hợp trong dữ liệu)

## RAG và LangChain hoạt động ở đâu trong code này?

- **Retrieval**: `vectorstore.as_retriever(...)` trong `app.py` — tìm 4 đoạn
  văn bản (sách) có embedding gần nhất với embedding của câu hỏi.
- **Augmented**: `create_stuff_documents_chain` nhét (stuff) các đoạn tìm được
  vào biến `{context}` trong prompt, trước khi đưa cho LLM.
- **Generation**: `ChatOpenAI` nhận prompt đã có ngữ cảnh và sinh câu trả lời.
- **LangChain** là lớp "keo dán" nối 3 bước trên (`create_retrieval_chain`)
  thành một pipeline gọi bằng một dòng `chain.invoke(...)`, thay vì bạn phải
  tự viết code gọi từng API riêng lẻ và nối kết quả lại bằng tay.

## Thử nghiệm thêm để hiểu sâu hơn

- Thêm sách mới vào `data/books.csv`, chạy lại `python ingest.py`, rồi hỏi về
  cuốn đó — bạn sẽ thấy hệ thống "biết" ngay mà không cần huấn luyện lại model nào.
- Đổi `k=4` thành `k=1` hoặc `k=8` trong `app.py` để thấy số lượng ngữ cảnh
  ảnh hưởng thế nào đến câu trả lời.
- In thử `result["context"]` trước khi đưa vào LLM để thấy rõ bước retrieval
  trả về gì, tách bạch với bước generation.
