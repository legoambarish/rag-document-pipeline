"""
extract.py - Document Block Extractor

Extracts text blocks (paragraphs) from a Microsoft Word document (.docx) and
saves them as structured JSON. Each block preserves the paragraph's text content
and its style name (e.g., "Heading 1", "Normal"), which is later used to identify
document structure for intelligent chunking.

This is the first step in the RAG (Retrieval-Augmented Generation) pipeline.

Usage:
    python extract.py

Input:
    input/source.docx - The Word document to process

Output:
    output/blocks.json - JSON array of extracted text blocks with style metadata
"""

from docx import Document
import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration - File paths for input and output
# ---------------------------------------------------------------------------
INPUT = Path("input/source.docx")   # Source Word document
OUTPUT = Path("output/blocks.json") # Extracted blocks in JSON format

# ---------------------------------------------------------------------------
# Document Loading and Block Extraction
# ---------------------------------------------------------------------------
# Load the Word document using python-docx library
doc = Document(INPUT)

# Extract all non-empty paragraphs as structured blocks
# Each block contains:
#   - text: The actual text content (stripped of leading/trailing whitespace)
#   - style: The paragraph's style name used for structural analysis
blocks = []
for para in doc.paragraphs:
    text = para.text.strip()
    
    # Skip empty paragraphs
    if not text:
        continue
    
    blocks.append({
        "text": text,
        "style": para.style.name  # e.g., "Heading 1", "Normal", "List Paragraph"
    })

# ---------------------------------------------------------------------------
# Output - Save extracted blocks to JSON
# ---------------------------------------------------------------------------
# Ensure output directory exists
OUTPUT.parent.mkdir(exist_ok=True)

# Write blocks to JSON file with UTF-8 encoding for international characters
with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(blocks, f, ensure_ascii=False, indent=2)

print(f"Extracted {len(blocks)} blocks → {OUTPUT}")
