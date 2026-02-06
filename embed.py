"""
embed.py - Vector Embedding Generator

Converts text chunks into dense vector embeddings using a pre-trained
sentence transformer model. Creates a FAISS index for efficient similarity
search, enabling fast retrieval of relevant context during query time.

The embedding model (all-MiniLM-L6-v2) produces 384-dimensional vectors that
capture semantic meaning, allowing retrieval based on meaning rather than
just keyword matching.

This is the third step in the RAG pipeline.

Usage:
    python embed.py

Input:
    output/chunks.json - Text chunks from chunk.py

Output:
    output/embeddings.npy - Raw embedding vectors (for backup/debugging)
    output/faiss.index   - FAISS index for fast similarity search
"""

import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss

# ---------------------------------------------------------------------------
# Configuration - File paths
# ---------------------------------------------------------------------------
CHUNKS = Path("output/chunks.json")      # Input: text chunks
EMB_OUT = Path("output/embeddings.npy")  # Output: raw embeddings (NumPy array)
INDEX_OUT = Path("output/faiss.index")   # Output: FAISS search index

# ---------------------------------------------------------------------------
# Load Text Chunks
# ---------------------------------------------------------------------------
with open(CHUNKS, "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Extract just the text content for embedding
texts = [c["text"] for c in chunks]

# ---------------------------------------------------------------------------
# Generate Embeddings
# ---------------------------------------------------------------------------
# Load the sentence transformer model
# all-MiniLM-L6-v2: Lightweight model with good performance, 384-dim output
# Suitable for semantic similarity and retrieval tasks
model = SentenceTransformer("all-MiniLM-L6-v2")

# Encode all texts into embeddings (shows progress bar for large datasets)
embeddings = model.encode(texts, show_progress_bar=True)

# ---------------------------------------------------------------------------
# Save Raw Embeddings
# ---------------------------------------------------------------------------
# Convert to float32 for FAISS compatibility and save as NumPy array
embeddings = np.array(embeddings).astype("float32")
np.save(EMB_OUT, embeddings)

# ---------------------------------------------------------------------------
# Build and Save FAISS Index
# ---------------------------------------------------------------------------
# Create a flat L2 (Euclidean distance) index
# For larger datasets, consider using IVF or HNSW indexes for faster search
index = faiss.IndexFlatL2(embeddings.shape[1])  # 384 dimensions

# Add all embeddings to the index
index.add(embeddings)

# Save the index to disk
faiss.write_index(index, str(INDEX_OUT))

print("Embeddings + FAISS index created")
print(f"  - Embeddings shape: {embeddings.shape}")
print(f"  - Index contains: {index.ntotal} vectors")
