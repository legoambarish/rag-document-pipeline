"""
chunk.py - Token-Aware Text Chunker

Converts extracted document blocks into semantically meaningful chunks optimized
for embedding and retrieval. Uses a two-phase approach:

1. Structural Grouping: Groups paragraphs under their section headings
2. Token-Based Splitting: Splits large sections into overlapping chunks that
   fit within embedding model token limits

Overlapping chunks ensure that context isn't lost at chunk boundaries, which
improves retrieval quality for questions that span multiple chunks.

This is the second step in the RAG pipeline.

Usage:
    python chunk.py

Input:
    output/blocks.json - Extracted blocks from extract.py

Output:
    output/chunks.json - Token-optimized chunks ready for embedding
"""

import json
from pathlib import Path
import tiktoken

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INPUT = Path("output/blocks.json")   # Input: extracted document blocks
OUTPUT = Path("output/chunks.json")  # Output: processed chunks

# Token limits for chunk sizing
# MAX_TOKENS: Maximum tokens per chunk (tuned for embedding models)
# OVERLAP: Tokens to overlap between consecutive chunks (maintains context)
MAX_TOKENS = 700
OVERLAP = 80

# Initialize the tokenizer (cl100k_base is used by OpenAI's newer models)
enc = tiktoken.get_encoding("cl100k_base")

# ---------------------------------------------------------------------------
# Load Extracted Blocks
# ---------------------------------------------------------------------------
with open(INPUT, "r", encoding="utf-8") as f:
    blocks = json.load(f)

# ---------------------------------------------------------------------------
# Phase 1: Structural Grouping
# ---------------------------------------------------------------------------
# Group paragraphs under their respective headings to maintain document hierarchy.
# Each section contains:
#   - title: The heading text (or None for content before the first heading)
#   - content: List of paragraph texts belonging to this section
sections = []
current = {"title": None, "content": []}

for b in blocks:
    # Detect headings by their style name (e.g., "Heading 1", "Heading 2")
    if b["style"].startswith("Heading"):
        # Save the current section if it has content
        if current["content"]:
            sections.append(current)
        # Start a new section with this heading
        current = {"title": b["text"], "content": []}
    else:
        # Add regular paragraphs to the current section
        current["content"].append(b["text"])

# Don't forget the last section
if current["content"]:
    sections.append(current)

# ---------------------------------------------------------------------------
# Phase 2: Token-Based Splitting with Overlap
# ---------------------------------------------------------------------------
def split_tokens(text):
    """
    Splits text into chunks that fit within MAX_TOKENS limit.
    
    Uses overlapping windows to ensure context continuity:
    - Each chunk contains up to MAX_TOKENS tokens
    - Consecutive chunks overlap by OVERLAP tokens
    
    Args:
        text: Input text to split
        
    Returns:
        List of text chunks, each within token limits
    """
    tokens = enc.encode(text)
    out = []
    i = 0
    
    while i < len(tokens):
        # Extract a window of MAX_TOKENS
        part = tokens[i : i + MAX_TOKENS]
        out.append(enc.decode(part))
        # Move forward, but keep OVERLAP tokens for context continuity
        i += MAX_TOKENS - OVERLAP
    
    return out


# ---------------------------------------------------------------------------
# Create Final Chunks
# ---------------------------------------------------------------------------
# Process each section and split into appropriately-sized chunks
chunks = []

for s in sections:
    # Combine title and content for each section
    base = (s["title"] or "") + "\n" + "\n".join(s["content"])
    
    # Split into token-limited chunks
    for piece in split_tokens(base):
        chunks.append({
            "title": s["title"],  # Preserve section title for context
            "text": piece
        })

# ---------------------------------------------------------------------------
# Save Chunks to JSON
# ---------------------------------------------------------------------------
with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print(f"Created {len(chunks)} chunks → {OUTPUT}")
