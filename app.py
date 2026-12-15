from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
import faiss
import numpy as np
import json
import os
import io
from fastapi import Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Load API key
load_dotenv()

# Create FastAPI application
app = FastAPI(title="RAG Document Chatbot")
app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )

# Connect to Groq
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("vector_store", exist_ok=True)

# Load existing FAISS index if available
index = None
chunks = []

if os.path.exists("vector_store/index.faiss"):
    index = faiss.read_index("vector_store/index.faiss")

    with open("vector_store/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)


# Question format
class Question(BaseModel):
    query: str


# Home API
#@app.get("/")
#def home():
 #   return {"message": "RAG Chatbot API is running!"}


# PDF Upload API
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    global index, chunks

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file."
        )

    try:
        file_bytes = await file.read()

        # Read uploaded PDF
        reader = PdfReader(io.BytesIO(file_bytes))

        # Extract and split text
        new_chunks = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            page_chunks = splitter.split_text(text)

            for chunk in page_chunks:
                new_chunks.append({
                    "text": chunk,
                    "page": page_number
                })

        if not new_chunks:
            raise HTTPException(
                status_code=400,
                detail="No readable text found in the PDF."
            )

        # Generate embeddings
        texts = [chunk["text"] for chunk in new_chunks]

        embeddings = model.encode(texts)
        embeddings = np.array(embeddings).astype("float32")

        # Create FAISS index
        new_index = faiss.IndexFlatL2(384)
        new_index.add(embeddings)

        # Save uploaded PDF
        with open("data/uploaded.pdf", "wb") as f:
            f.write(file_bytes)

        # Save FAISS index
        faiss.write_index(
            new_index,
            "vector_store/index.faiss"
        )

        # Save chunks
        with open("vector_store/chunks.json", "w", encoding="utf-8") as f:
            json.dump(new_chunks, f, ensure_ascii=False, indent=4)

        # Update active document
        index = new_index
        chunks = new_chunks

        return {
            "message": "PDF uploaded and processed successfully!",
            "filename": file.filename,
            "total_pages": len(reader.pages),
            "total_chunks": len(chunks)
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# Ask Question API
@app.post("/ask")
def ask_question(question: Question):

    if index is None or not chunks:
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF first."
        )

    query = question.query

    # Generate question embedding
    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    # Search FAISS
    k = min(3, len(chunks))
    distances, indices = index.search(query_embedding, k)

    # Collect context
    context = ""

    for i in indices[0]:
        if i != -1:
            context += (
                f"\nPage {chunks[i]['page']}:\n"
                f"{chunks[i]['text']}\n"
            )

    # Generate answer using Groq
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using only the provided PDF context. "
                    "If the answer is not present, say it is not "
                    "available in the uploaded PDF."
                )
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\nQuestion: {query}"
            }
        ],
        temperature=0.2
    )

    answer = response.choices[0].message.content

    return {
        "question": query,
        "answer": answer
    }
