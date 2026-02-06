"""
enrich.py - LLM-Based Content Enrichment

Processes raw text chunks through a local LLM (via Ollama) to create enriched,
structured knowledge blocks optimized for retrieval. Each chunk is transformed
into a well-organized format with:
- A unique, content-specific section title
- Primary entity/company identification
- High-signal topic tags
- Concise, factual bullet points

This enrichment step improves retrieval quality by making content more
searchable and semantically meaningful.

Requires: Ollama installed locally with the specified model downloaded.

Usage:
    python enrich.py

Input:
    output/output.json - Text chunks to enrich

Output:
    output/enriched_rag.txt - Enriched knowledge blocks in structured format
"""

import json
import subprocess
from pathlib import Path
import os

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CHUNKS_FILE = Path("output/output.json")      # Input: raw text chunks
OUTPUT_FILE = Path("output/enriched_rag.txt") # Output: enriched knowledge blocks

# LLM model to use (must be available in Ollama)
MODEL = "mistral:7b"

# Text length limits for processing
MAX_INPUT_CHARS = 2000  # Maximum characters to send to LLM per chunk
MIN_INPUT_CHARS = 400   # Minimum characters required (skip tiny fragments)

# ---------------------------------------------------------------------------
# Prompt Template
# ---------------------------------------------------------------------------
# This prompt instructs the LLM to convert raw text into structured
# investment-research knowledge blocks while preserving factual accuracy.
PROMPT_TEMPLATE = """You are converting a factual document chunk into a structured
investment-research knowledge block.

STRICT RULES (MANDATORY):
- Do NOT invent facts, numbers, or entities
- Do NOT speculate or add opinions
- Do NOT refer to documents, reports, transcripts, or sources
- Preserve all concrete data exactly as written
- If information is missing, OMIT it
- Write in concise, analyst-style language
- Limit output to a maximum of 180 words

CRITICAL TITLE RULES:
- Generate a UNIQUE section title for THIS chunk only
- The title MUST reference a specific idea, metric, strategy, or risk from the text
- The title MUST NOT be generic (e.g., "Company Overview", "Strategy & Growth")
- The title MUST be different from titles that could apply to adjacent chunks
- If two chunks had swapped titles, they should sound incorrect

TASK:
1. Generate a UNIQUE, content-specific SECTION TITLE derived strictly from the text.
2. Identify the PRIMARY ENTITY (company, industry, or market).
3. Identify 3–6 high-signal TOPICS.
4. Produce concise factual insights derived ONLY from the text.

OUTPUT FORMAT (EXACT):

=== <Unique, content-specific section title> ===
ENTITY: <Primary entity or industry>
TOPICS: <Comma-separated topics>

<6–10 concise factual bullets or short paragraphs>

TEXT:
{text}
"""


def call_ollama(prompt: str) -> str:
    """
    Sends a prompt to the local Ollama LLM and returns the response.
    
    Args:
        prompt: The full prompt text to send to the model
        
    Returns:
        The model's response text (stripped of whitespace)
        
    Raises:
        RuntimeError: If Ollama returns a non-zero exit code
    """
    result = subprocess.run(
        ["ollama", "run", MODEL],
        input=prompt,
        capture_output=True,
        encoding="utf-8",
        errors="ignore"  # Handle any encoding issues gracefully
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    return result.stdout.strip()


# ---------------------------------------------------------------------------
# Load Input Chunks
# ---------------------------------------------------------------------------
with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Ensure output directory exists
OUTPUT_FILE.parent.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Process and Enrich Each Chunk
# ---------------------------------------------------------------------------
written = 0

with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
    for i, chunk in enumerate(chunks, start=1):
        raw_text = chunk["text"]

        # Skip chunks that are too small (likely overlap fragments)
        # These usually don't contain enough context for meaningful enrichment
        if len(raw_text) < MIN_INPUT_CHARS:
            continue

        # Truncate very long texts to prevent LLM context overflow
        text = raw_text[:MAX_INPUT_CHARS]
        title = chunk.get("title") or "Untitled Section"

        # Build the prompt with the current chunk's content
        prompt = PROMPT_TEMPLATE.format(
            title=title,
            text=text
        )

        # Process through LLM
        print(f"Processing chunk {i}/{len(chunks)}...")
        enriched = call_ollama(prompt)

        # Write enriched content to output file
        if enriched:
            out.write(enriched)
            out.write("\n\n")

            # Force write to disk immediately (important for crash recovery)
            # This ensures no data is lost if the script is interrupted
            out.flush()          # Flush Python's internal buffer
            os.fsync(out.fileno())  # Force OS to write to disk

            written += 1

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("=" * 40)
print(f"Done. Enriched blocks written: {written}")
print(f"Output file: {OUTPUT_FILE}")
