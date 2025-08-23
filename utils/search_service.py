import os
from fastapi.responses import JSONResponse
import google.generativeai as genai
from vectordb import embed


async def perform_search_with_context(doc_id: str, query: str, top_k: int = 10):
    res = embed(query, top_k, doc_id)

    results = []
    for m in getattr(res, "matches", []) or []:
        meta = getattr(m, "metadata", {}) or {}
        if float(m.score) > 0.2:
            results.append({
                "score": float(m.score),
                "text": meta.get("text") or meta.get("chunk_text") or "",
                "doc_id": meta.get("doc_id"),
                "page": meta.get("page"),
                "page_span_start": meta.get("page_span_start"),
                "page_span_end": meta.get("page_span_end"),
                "id": getattr(m, "id", None),
            })
            break

    numbered_sources = []
    for i, r in enumerate(results, start=1):
        p = r["page"]
        p_str = f"(p. {p}) " if p is not None else ""
        numbered_sources.append(f"[{i}] {p_str}{r['text']}")

    context = "\n\n".join(numbered_sources)

    prompt = (
    "You are a helpful assistant."
    "If the user's input is just a greeting (like hi, hello, hey), simply respond with a warm greeting "
    "WITHOUT referring to sources.\n\n"
    "Otherwise, answer ONLY using the provided sources. "
    "If the answer is not contained in the sources, say you don't have enough information.\n\n"
    f"Question: {query}\n\n"
    f"Sources:\n{context}"
    )


    model = genai.GenerativeModel("gemini-1.5-flash")
    resp = model.generate_content(prompt)

    return JSONResponse({
        "query": query,
        "answer": getattr(resp, "text", str(resp)),
        "references": [
            {
                "index": i + 1,
                "doc_id": r["doc_id"],
                "page": r["page"],
                "score": r["score"],
                "id": r["id"],
                "span": [r["page_span_start"], r["page_span_end"]],
                "snippet": r["text"],
            }
            for i, r in enumerate(results)
        ],
    })
