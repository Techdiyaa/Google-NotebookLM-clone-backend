import fitz
from io import BytesIO
from typing import List, Dict
from pypdf import PdfReader


def extract_text_from_pdf(pdf_path: str) -> List[str]:
    """Extract text page by page from PDF"""
    doc = fitz.open(pdf_path)
    pages = []
    for i in range(len(doc)):
        text = doc[i].get_text("text")
        pages.append(text or "")
    doc.close()
    return pages


def chunk_text(t: str, size: int = 800, overlap: int = 120):

    t = " ".join(t.split())
    chunks = []
    i = 0
    step = max(1, size - overlap)
    while i < len(t):
        chunks.append(t[i:i+size])
        i += step
    return chunks


def chunk_text_pagewise(page_text: str, page_num: int, size: int = 800, overlap: int = 120):

    t = " ".join(page_text.split())
    chunks = []
    i = 0
    step = max(1, size - overlap)
    while i < len(t):
        chunk = t[i:i+size]
        chunks.append({
            "text": chunk,
            "page": page_num,                 
            "page_span": [i, min(i+size, len(t))]  
        })
        i += step
    return chunks


def extract_text_by_page_pypdf(data: bytes) -> List[str]:

    reader = PdfReader(BytesIO(data))
    pages_text = []
    for p in reader.pages:
        txt = p.extract_text() or ""
        pages_text.append(txt)
    return pages_text
