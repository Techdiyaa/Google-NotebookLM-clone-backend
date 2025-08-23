import fitz  # PyMuPDF
from typing import List, Dict
import io
from fastapi import HTTPException

from pdfminer.high_level import extract_text
from pypdf import PdfReader

# Extract text per page
def extract_pdf_text_pages(pdf_path: str) -> List[str]:
    doc = fitz.open(pdf_path)
    pages = []
    for i in range(len(doc)):
        text = doc[i].get_text("text")
        pages.append(text or "")
    doc.close()
    return pages


# Chunk a single page's text with overlap
def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    if not text:
        return []
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


# Build page-aware chunks
def build_page_chunks(pages: List[str], chunk_size: int = 1200, overlap: int = 200):
    """
    Returns list of dicts: {"page": int, "text": str}
    """
    results = []
    for page_idx, page_text in enumerate(pages, start=1):
        for ch in chunk_text(page_text, chunk_size, overlap):
            results.append({"page": page_idx, "text": ch})
    return results


def extract_text_pdfminer(pdf_bytes: bytes) -> str:
    # pdfminer works well for flowing text
    with io.BytesIO(pdf_bytes) as fh:
        return extract_text(fh) or ""

def extract_meta_pypdf(pdf_bytes: bytes) -> Dict[str, any]:
    with io.BytesIO(pdf_bytes) as fh:
        reader = PdfReader(fh)
        if reader.is_encrypted:
            try:
                reader.decrypt("")  
            except Exception as e:
                raise HTTPException(400, f"Encrypted PDF not supported: {e}")
        info = reader.metadata or {}
        return {
            "pages": len(reader.pages),
            "producer": getattr(info, "producer", None),
            "author": getattr(info, "author", None),
            "title": getattr(info, "title", None),
            "creator": getattr(info, "creator", None),
            "subject": getattr(info, "subject", None),
        }