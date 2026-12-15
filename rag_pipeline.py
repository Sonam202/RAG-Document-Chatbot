
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json
import os

# Load API key
load_dotenv()

# Connect to Groq
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load saved FAISS index
index = faiss.read_index("vector_store/index.faiss")

# Load saved text chunks
with open("vector_store/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Ask user a question
query = input("Ask your question: ")

# Convert question into embedding
query_embedding = model.encode([query])
query_embedding = np.array(query_embedding).astype("float32")

# Search relevant chunks
k = min(3, len(chunks))
distances, indices = index.search(query_embedding, k)

# Collect relevant information
context = ""

for i in indices[0]:
    context += (
        f"\nPage {chunks[i]['page']}:\n"
        f"{chunks[i]['text']}\n"
    )

# Send question and context to LLM
response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "system",
            "content": (
                "Answer the question using only the provided "
                "document context. If the answer is not present "
                "in the context, say that it is not available "
                "in the uploaded PDF."
            )
        },
        {
            "role": "user",
            "content": f"""
            Document Context:
            {context}

            Question:
            {query}
            """
        }
    ],
    temperature=0.2
)

# Display final answer
print("\nChatbot Answer:")
print(response.choices[0].message.content)
