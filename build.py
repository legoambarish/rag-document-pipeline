"""
build.py - Complete RAG Pipeline (Single Script)

A standalone script that performs the entire document processing pipeline:
1. Extract text blocks from a Word document
2. Group blocks by document structure (headings)
3. Split into token-limited chunks with overlap
4. Save as both plain text and JSON formats

This is a combined version of extract.py + chunk.py that outputs directly
to formatted files. Use this for quick one-step processing.

For the full pipeline with embeddings and enrichment, run the individual
scripts in sequence: extract.py → chunk.py → embed.py

Usage:
    python build.py

Input:
    input/source.docx - The Word document to process

Output:
    output/rag_source.txt  - Human-readable chunked text
    output/rag_source.json - Structured chunks in JSON format
"""

from docx import Document
import tiktoken
from pathlib import Path
import json

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INPUT_DOC = Path("input/source.docx")       # Source Word document
OUTPUT_TXT = Path("output/rag_source.txt")  # Output: formatted text file
OUTPUT_JSON = Path("output/rag_source.json") # Output: JSON for further processing

# Token limits for chunking
MAX_TOKENS = 700  # Maximum tokens per chunk (suitable for most embedding models)
OVERLAP = 80      # Overlap between consecutive chunks (maintains context)

# Initialize tokenizer (cl100k_base is used by OpenAI's GPT-4 and embeddings)
enc = tiktoken.get_encoding("cl100k_base")

# Load the Word document
doc = Document(INPUT_DOC)

# ---------------------------------------------------------------------------
# Step 1: Extract Text Blocks
# ---------------------------------------------------------------------------
# Parse all non-empty paragraphs, preserving their style information
# for structural analysis in the next step.
blocks = []
for para in doc.paragraphs:
    text = para.text.strip()
    if not text:
        continue
    blocks.append({
        "text": text,
        "style": para.style.name  # e.g., "Heading 1", "Normal"
    })

# ---------------------------------------------------------------------------
# Step 2: Structural Chunking (Group by Headings)
# ---------------------------------------------------------------------------
# Group consecutive paragraphs under their section headings.
# This preserves document hierarchy and improves chunk coherence.
sections = []
current = {"title": None, "content": []}

for b in blocks:
    if b["style"].startswith("Heading"):
        # Save current section and start a new one
        if current["content"]:
            sections.append(current)
        current = {"title": b["text"], "content": []}
    else:
        current["content"].append(b["text"])

# Don't forget the last section
if current["content"]:
    sections.append(current)

# ---------------------------------------------------------------------------
# Step 3: Token-Aware Splitting
# ---------------------------------------------------------------------------
def split_tokens(text):
    """
    Splits text into overlapping chunks that fit within token limits.
    
    Uses a sliding window approach:
    - Window size: MAX_TOKENS
    - Step size: MAX_TOKENS - OVERLAP
    
    Args:
        text: Input text to split
        
    Returns:
        List of text chunks, each within MAX_TOKENS limit
    """
    tokens = enc.encode(text)
    parts = []
    i = 0
    
    while i < len(tokens):
        part = tokens[i : i + MAX_TOKENS]
        parts.append(enc.decode(part))
        i += MAX_TOKENS - OVERLAP
    
    return parts


# Process all sections into final chunks
rag_chunks = []
chunk_id = 1

for s in sections:
    # Combine title and content
    base_text = ((s["title"] or "") + "\n" + "\n".join(s["content"])).strip()
    
    # Split into appropriately-sized pieces
    for piece in split_tokens(base_text):
        rag_chunks.append({
            "chunk_id": chunk_id,
            "title": s["title"],
            "text": piece
        })
        chunk_id += 1

# ---------------------------------------------------------------------------
# Step 4: Write Human-Readable Text Output
# ---------------------------------------------------------------------------
# Create output directory if it doesn't exist
OUTPUT_TXT.parent.mkdir(exist_ok=True)

with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
    for c in rag_chunks:
        f.write(f"=== CHUNK {c['chunk_id']:04d} ===\n")
        if c["title"]:
            f.write(f"TITLE: {c['title']}\n\n")
        f.write(c["text"])
        f.write("\n\n")

# ---------------------------------------------------------------------------
# Step 5: Write JSON Output (for programmatic use)
# ---------------------------------------------------------------------------
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(rag_chunks, f, ensure_ascii=False, indent=2)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print(f"RAG source created:")
print(f"  - {OUTPUT_TXT}")
print(f"  - {OUTPUT_JSON}")
print(f"  - Total chunks: {len(rag_chunks)}")
