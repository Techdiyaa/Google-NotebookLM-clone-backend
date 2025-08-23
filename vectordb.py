import os, uuid, gc
from typing import Iterable, List
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

INDEX_NAME = "pdf-embeddings"
EMB_DIM = 768   # Gemini

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

# delete if it exists
if INDEX_NAME in [i.name for i in pc.list_indexes()]:
    pc.delete_index(INDEX_NAME)

# create new with correct dimension
pc.create_index(
    name=INDEX_NAME,
    dimension=EMB_DIM,
    metric="cosine",
    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
)
index = pc.Index(INDEX_NAME)


def batched(iterable: Iterable[str], batch_size: int) -> Iterable[List[str]]:
    batch = []
    for x in iterable:
        batch.append(x)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def embed_batch(texts: List[str]) -> List[List[float]]:
    """Get embeddings for a batch of texts using Gemini"""
    if len(texts) == 1:
        resp = genai.embed_content(
            model="models/embedding-001",
            content=texts[0]
        )
        return [resp["embedding"]]   # shape: (1, 768)
    else:
        resp = genai.embed_content(
            model="models/embedding-001",
            content=texts
        )
        return [e["embedding"] for e in resp["embeddings"]]

def add_chunks_streaming(doc_id: str, items, batch_size: int = 32):
    """
    items: iterable of (text: str, meta: dict) pairs
    """
    buffer_texts: List[str] = []
    buffer_meta: List[dict] = []
    buffer_ids: List[str] = []

    def flush():
        nonlocal buffer_texts, buffer_meta, buffer_ids
        if not buffer_texts:
            return
        # 1) Embed this batch
        embs = embed_batch(buffer_texts)

        # 2) Build Pinecone upsert payload
        upsert_batch = []
        for vec_id, e, meta in zip(buffer_ids, embs, buffer_meta):
            page = meta.get("page")
            if page is not None:
                page = int(page)
            span = meta.get("page_span") or [0, 0]
            span = [int(span[0]), int(span[1])]

            md = {
                "doc_id": str(doc_id),
                "page": page,
                "page_span_start": span[0],
                "page_span_end": span[1],
                "text": str(meta.get("text", "")) or str(meta.get("chunk_text", "")) or "",
            }

            upsert_batch.append({
                "id": vec_id,
                "values": e,
                "metadata": md
            })

        index.upsert(vectors=upsert_batch, namespace="pdfs")

        # 3) Clear buffers
        buffer_texts.clear()
        buffer_meta.clear()
        buffer_ids.clear()
        gc.collect()

    for i, (text, meta) in enumerate(items):
        meta = dict(meta) if meta else {}
        meta.setdefault("chunk_text", text)

        buffer_texts.append(text)
        buffer_meta.append(meta)
        buffer_ids.append(f"{doc_id}:{i}")

        if len(buffer_texts) >= batch_size:
            flush()

    flush()
    return {"ok": True}


def embed(query: str, top_k: int, doc_id: str):
    qv = embed_batch([query])[0]
    filt = {"doc_id": {"$eq": doc_id}} if doc_id else None

    res = index.query(
        vector=qv,
        top_k=top_k,
        namespace="pdfs",
        filter=filt,
        include_metadata=True
    )
    return res
