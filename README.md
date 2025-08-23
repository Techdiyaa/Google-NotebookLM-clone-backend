# NotebookLM Clone Backend

This is a backend service for a NotebookLM-like application, supporting PDF uploads, chunking, semantic search, and Gemini-powered Q&A.

## Features

- Upload PDF files and extract text by page
- Chunk text for semantic search
- Store and search embeddings using Pinecone
- Answer questions with citations using Gemini

## Installation

1. **Create and activate a Python virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Start the FastAPI server:**
   ```bash
   uvicorn main:app --reload
   ```

2. **API Endpoints:**
   - `POST /api/upload/pdf` — Upload a PDF file
   - `POST /api/search` — Search with a query and get answers with citations


