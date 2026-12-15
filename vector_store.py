
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Sample text chunks
chunks = [
    "Machine Learning is a part of Artificial Intelligence.",
    "Python is a programming language.",
    "Deep Learning uses neural networks."
]

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
embeddings = model.encode(chunks)

# Convert embeddings to float32
embeddings = np.array(embeddings).astype("float32")

# Create FAISS index
index = faiss.IndexFlatL2(384)

# Store embeddings in FAISS
index.add(embeddings)

print("Embeddings stored successfully!")

# Search for similar text
query = "What is Machine Learning?"

query_embedding = model.encode([query])
query_embedding = np.array(query_embedding).astype("float32")

distances, indices = index.search(query_embedding, k=2)

print("\nRelevant chunks:")

for i in indices[0]:
    print(chunks[i])
