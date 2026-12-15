
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json

# 1. Read PDF
reader = PdfReader("data/sample.pdf")

# 2. Extract text and create chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = []

for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    page_chunks = splitter.split_text(text)

    for chunk in page_chunks:
        chunks.append({
            "text": chunk,
            "page": page_number
        })

if not chunks:
    raise ValueError("No text found in the PDF.")

print("Total chunks:", len(chunks))

# 3. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 4. Generate embeddings
texts = [chunk["text"] for chunk in chunks]
embeddings = model.encode(texts)

embeddings = np.array(embeddings).astype("float32")

# 5. Create FAISS index
index = faiss.IndexFlatL2(384)
index.add(embeddings)

# 6. Save FAISS index
faiss.write_index(index, "vector_store/index.faiss")

# 7. Save chunks
with open("vector_store/chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=4)

print("PDF successfully stored in FAISS!")

# 8. Search your PDF
query = input("\nAsk a question about your PDF: ")

query_embedding = model.encode([query])
query_embedding = np.array(query_embedding).astype("float32")

k = min(3, len(chunks))
distances, indices = index.search(query_embedding, k)

print("\nRelevant information from PDF:")

for i in indices[0]:
    print("\nPage:", chunks[i]["page"])
    print(chunks[i]["text"])
