"""
query.py - Interactive RAG Query Interface

Provides a command-line interface for querying the RAG knowledge base.
Uses semantic similarity search to find the most relevant chunks for any
natural language question.

How it works:
1. User enters a question in natural language
2. Question is embedded using the same model used for document chunks
3. FAISS finds the k most similar document chunks
4. Retrieved context is displayed for the user

This is the query step in the RAG pipeline (run after embed.py).

Usage:
    python query.py
    
    Then enter questions at the prompt. Type 'exit' or 'quit' to stop.

Input:
    output/chunks.json - Document chunks (for text retrieval)
    output/faiss.index - Vector index (for similarity search)
"""

import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration - File paths
# ---------------------------------------------------------------------------
CHUNKS = Path("output/chunks.json")   # Text chunks for retrieval
INDEX = Path("output/faiss.index")    # FAISS index for similarity search

# ---------------------------------------------------------------------------
# Load Data and Initialize Model
# ---------------------------------------------------------------------------
# Load the original text chunks (we'll retrieve text by index position)
with open(CHUNKS, "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Load the FAISS index
index = faiss.read_index(str(INDEX))

# Load the same embedding model used during indexing
# IMPORTANT: Must match the model used in embed.py for consistent results
model = SentenceTransformer("all-MiniLM-L6-v2")


def ask(question: str, k: int = 5) -> list:
    """
    Retrieves the top-k most relevant document chunks for a question.
    
    Args:
        question: Natural language query from the user
        k: Number of chunks to retrieve (default: 5)
        
    Returns:
        List of text strings from the most relevant chunks
    """
    # Embed the question using the same model
    q = model.encode([question]).astype("float32")
    
    # Search the FAISS index for nearest neighbors
    # Returns distances and indices of the k closest vectors
    _, idx = index.search(q, k)
    
    # Retrieve the actual text content for each matched chunk
    return [chunks[i]["text"] for i in idx[0]]


# ---------------------------------------------------------------------------
# Interactive Query Loop
# ---------------------------------------------------------------------------
print("=" * 50)
print("RAG Query Interface")
print("Enter your questions below. Type 'exit' or 'quit' to stop.")
print("=" * 50)

while True:
    # Get user question
    q = input("\nQuestion: ")
    
    # Check for exit commands
    if q.lower() in {"exit", "quit"}:
        print("Goodbye!")
        break
    
    # Retrieve relevant context
    results = ask(q)
    
    # Display retrieved chunks
    print("\n--- RETRIEVED CONTEXT ---")
    for i, r in enumerate(results, 1):
        print(f"\n[Chunk {i}]")
        print(r[:500], "\n")  # Show first 500 chars of each chunk
