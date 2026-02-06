# RAG Document Pipeline

A **local-first Python pipeline** for converting Word documents into **RAG-ready knowledge bases**.  
Designed for **structure preservation, token-aware chunking, and semantic retrieval**—without cloud lock-in.

This project prioritizes **determinism, inspectability, and modularity** over end-to-end automation.

---

## What This Is (and Is Not)

**This is:**
- A deterministic document → chunks → vectors → search pipeline
- Optimized for semantic retrieval, not generative writing
- Fully local (except optional model downloads)

**This is not:**
- A web app
- A hosted RAG service
- An opinionated framework

---

## Features

- **Document Extraction** – Parse `.docx` files while preserving heading hierarchy and style metadata
- **Token-Aware Chunking** – Overlapping chunks sized by tokenizer limits
- **Vector Embeddings** – Sentence Transformer–based semantic embeddings
- **FAISS Indexing** – Fast, in-memory similarity search
- **LLM Enrichment (Optional)** – Local enrichment via Ollama
- **Interactive Querying** – CLI-based semantic search with context retrieval

---

## Prerequisites

- **Python 3.10 or 3.11** (recommended)
- **pip** for package installation
- **Ollama** (optional) – Only required if you want LLM-powered enrichment

---

## Installation

```bash
git clone https://github.com/yourusername/rag-document-pipeline.git
cd rag-document-pipeline
pip install -r requirements.txt
```

### Optional: LLM Enrichment
Requires [Ollama](https://ollama.ai/) installed locally.

```bash
ollama pull mistral:7b
```

---

## Quick Start

### 1. Add Your Document
Place your Word document at:

```
input/source.docx
```

### 2. Run the Pipeline

#### Option A: Single-Step (Extract + Chunk)
```bash
python build.py
```

Outputs:
- `output/rag_source.txt`
- `output/rag_source.json`

> **Note:** This does not generate embeddings or a FAISS index.

#### Option B: Full RAG Pipeline
```bash
python extract.py   # Extract structured blocks from .docx
python chunk.py     # Token-aware chunking with overlap
python embed.py     # Generate embeddings + FAISS index
```

**What each script does:**

| Script | Description | Output |
|--------|-------------|--------|
| `extract.py` | Extracts paragraphs from `.docx` with style metadata (headings, body text) | `blocks.json` |
| `chunk.py` | Splits blocks into token-limited chunks with configurable overlap | `chunks.json` |
| `embed.py` | Generates vector embeddings and builds FAISS index | `embeddings.npy`, `faiss.index` |

---

### 3. Query the Knowledge Base
```bash
python query.py
```

Enter natural-language questions to retrieve semantically similar chunks.

#### Example Session (Illustrative)

```
==================================================
RAG Query Interface
Enter your questions below. Type 'exit' or 'quit' to stop.
==================================================

Question: What is the refund policy?

--- RETRIEVED CONTEXT ---

[Chunk 1]
Refunds are processed within 7-10 business days. Customers must
submit a refund request through the support portal with their
order ID and reason for the refund...

[Chunk 2]
The company offers a 30-day money-back guarantee on all digital
products. Physical products must be returned in original packaging...

[Chunk 3]
Partial refunds may be issued for subscription cancellations
based on the remaining days in the billing cycle...
```

---

### 4. Optional: Enrich Content with LLM
```bash
python enrich.py
```

Produces structured, high-signal enrichment using a local model.

---

## Input Document Requirements

For best results, your `.docx` document should:

- **Use heading styles** – The pipeline recognizes Word's built-in styles like "Heading 1", "Heading 2", etc. to preserve document structure
- **Avoid complex formatting** – Tables, images, and embedded objects are not extracted (text-only)
- **Use consistent styling** – Paragraphs with "Normal" style are treated as body text
- **Be text-based** – Scanned documents (images of text) will not work; use OCR first

**Supported styles:**
- Heading 1, Heading 2, Heading 3, etc.
- Normal (body text)
- List Paragraph
- Any custom paragraph style (preserved as-is)

---

## Project Structure

```
├── input/
│   └── source.docx         # Your input document
├── output/
│   ├── blocks.json         # Extracted paragraphs with styles
│   ├── chunks.json         # Token-limited text chunks
│   ├── embeddings.npy      # Numpy array of vectors
│   ├── faiss.index         # Searchable vector index
│   └── enriched_rag.txt    # LLM-enriched output (optional)
├── extract.py              # Step 1: Document extraction
├── chunk.py                # Step 2: Token-aware chunking
├── embed.py                # Step 3: Embedding + indexing
├── enrich.py               # Optional: LLM enrichment
├── query.py                # Interactive search interface
├── build.py                # All-in-one extraction + chunking
├── requirements.txt
└── README.md
```

---

## Configuration

### Chunking
Defined in `chunk.py` and `build.py`:
- `MAX_TOKENS` (default: 700)
- `OVERLAP` (default: 80)

### Embeddings
Defined in `embed.py` and `query.py`:
- Default model: `all-MiniLM-L6-v2` (384-dim)
- Swappable with any Sentence Transformer model

### Enrichment (Optional)
Defined in `enrich.py`:
- Model: `mistral:7b`
- Input size controls to avoid context overflow

---

## Troubleshooting

### FAISS Installation Fails

**Windows:**
```bash
pip install faiss-cpu  # Python 3.10–3.11
```
If that fails, try:
```bash
conda install -c conda-forge faiss-cpu
```

**Linux/Mac:**
The `faiss-cpu` package should install directly. If you encounter issues:
```bash
pip install --upgrade pip
pip install faiss-cpu --no-cache-dir
```

### Ollama Not Running (for enrich.py)

If you see connection errors when running `enrich.py`:

1. Ensure Ollama is installed: [ollama.ai](https://ollama.ai/)
2. Start the Ollama service:
   ```bash
   ollama serve
   ```
3. Pull the required model:
   ```bash
   ollama pull mistral:7b
   ```

### Empty or No Results from Query

- Ensure you've run the full pipeline (`extract.py` → `chunk.py` → `embed.py`)
- Check that `output/faiss.index` and `output/chunks.json` exist
- Verify your source document contains extractable text (not scanned images)

### Out of Memory Errors

For large documents, try:
- Reducing `MAX_TOKENS` in `chunk.py`
- Processing documents in batches
- Using a smaller embedding model

---

## Dependencies

- `python-docx` – Word document parsing
- `tiktoken` – Token counting for chunking
- `sentence-transformers` – Embedding generation
- `faiss-cpu` – Vector similarity search
- `numpy` – Array operations

---

## License

MIT License.  
Use, modify, and extend freely.
