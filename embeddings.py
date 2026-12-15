
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Sample text chunks
chunks = [
    "Machine Learning is a part of Artificial Intelligence.",
    "Python is a programming language.",
    "Deep Learning uses neural networks."
]

# Generate embeddings
embeddings = model.encode(chunks)

# Display embeddings
print("Embeddings:")
print(embeddings)

print("\nShape:", embeddings.shape)
