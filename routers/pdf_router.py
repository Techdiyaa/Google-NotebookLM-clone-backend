import os
from typing import List, Dict
from fastapi import APIRouter, Body, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import google.generativeai as genai

from utils.pdf_processor import extract_text_by_page_pypdf, chunk_text_pagewise
from utils.search_service import perform_search_with_context
from vectordb import add_chunks_streaming
from pdf_utils import extract_meta_pypdf

router = APIRouter(prefix="/api", tags=["pdf"])

MAX_BYTES = 20 * 1024 * 1024

@router.post("/upload/pdf")
async def upload_pdf_endpoint(file: UploadFile = File(...)):
    if not file.content_type or "pdf" not in file.content_type.lower():
        raise HTTPException(415, "Only application/pdf files are accepted.")

    data = await file.read()
    if len(data) == 0:
        raise HTTPException(400, "Empty file.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"File too large. Limit is {MAX_BYTES//(1024*1024)} MB.")


    try:
        meta = extract_meta_pypdf(data)
        meta_error = None
    except HTTPException:
        raise
    except Exception as e:
        meta = {"pages": None}
        meta_error = f"Metadata read failed: {e}"

    try:
        pages = extract_text_by_page_pypdf(data)
    except Exception as e:
        raise HTTPException(400, f"Could not extract text: {e}")


    all_chunks: List[Dict[str, any]] = []
    for idx, page_text in enumerate(pages, start=1):
        all_chunks.extend(chunk_text_pagewise(page_text, idx, size=800, overlap=120))


    doc_id = file.filename or "doc"
    items = [(c["text"], {"doc_id": doc_id, "page": c["page"], "page_span": c["page_span"]})
             for c in all_chunks]
    result = add_chunks_streaming(doc_id, items, batch_size=32)

    payload = {
        "filename": file.filename,
        "pages": len(pages),
        "chunks": len(all_chunks),
        "index_result": result,
        "meta_error": meta_error,
    }
    return JSONResponse(payload)


@router.post("/search")
async def search_endpoint(
    doc_id: str,
    query: str = Body(..., embed=True),
    top_k: int = 10
):
    return await perform_search_with_context(doc_id, query, top_k)
