#!/usr/bin/env python3
# scripts/ingest_to_faiss.py
"""
Usage:
  python scripts/ingest_to_faiss.py outputs/escorts_agm.json \
      --index_dir faiss_db_mpnet \
      --model all-mpnet-base-v2

This script:
- Parses BurDoc-style extracted JSON (PDF text + tables)
- Flattens tables into readable rows ("label: value")
- Creates embeddings and stores them in FAISS for local RAG search
"""

import json
import argparse
import os
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss


# --------------------- TEXT CHUNKER ---------------------
def chunk_text(text: str, chunk_size=1000, overlap=200):
    """Split long text into overlapping chunks for vectorization."""
    if not text:
        return []
    text = text.replace("\r\n", " ").replace("\n", " ")
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + chunk_size, L)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == L:
            break
        start = max(0, end - overlap)
    return chunks


# --------------------- BURDOC PARSER ---------------------
def extract_corpus_from_burdoc(burdoc_json_path: Path):
    """Extract readable text corpus from BurDoc-style structured JSON."""
    j = json.load(open(burdoc_json_path, "r", encoding="utf-8"))
    docs = []

    content = j.get("content") or j.get("pages") or {}
    if not isinstance(content, dict):
        # fallback: just take the top-level text
        bigtext = j.get("text") or j.get("raw_text") or ""
        return [{"page": 0, "text": bigtext}]

    for p in sorted(content.keys(), key=lambda x: int(x)):
        page_blocks = content[p]
        page_texts = []

        for block in page_blocks:
            # Base text
            t = block.get("text") or block.get("block_text") or ""
            if t:
                page_texts.append(t)

            # Flatten tables — merge cells into readable text
            if "table" in block:
                tbl = block["table"]
                if isinstance(tbl, list):
                    flat_rows = []
                    for row in tbl:
                        if isinstance(row, list):
                            # join each row into label:value pairs if possible
                            row = [str(x).strip() for x in row if str(x).strip()]
                            if len(row) >= 2:
                                formatted = " | ".join(row)
                                flat_rows.append(formatted)
                            elif row:
                                flat_rows.append(row[0])
                        else:
                            flat_rows.append(str(row))
                    # Join all rows into one block
                    joined_table = " ".join(flat_rows)
                    page_texts.append(joined_table)

            # Handle 'items' arrays (for bullet text)
            if "items" in block and isinstance(block["items"], list):
                for it in block["items"]:
                    text = it.get("text") or it.get("block_text") or ""
                    if text:
                        page_texts.append(text)

        page_text = "\n".join(page_texts).strip()
        docs.append({"page": int(p), "text": page_text})

    return docs


# --------------------- MAIN PIPELINE ---------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("burdoc_json", help="Path to BurDoc JSON file")
    ap.add_argument("--index_dir", default="faiss_db", help="FAISS index output directory")
    ap.add_argument("--model", default="all-MiniLM-L6-v2", help="Embedding model name")
    ap.add_argument("--chunk_size", type=int, default=1000)
    ap.add_argument("--overlap", type=int, default=200)
    args = ap.parse_args()

    burdoc_json = Path(args.burdoc_json)
    assert burdoc_json.exists(), f"{burdoc_json} not found"

    print(f"📄 Loading corpus from {burdoc_json} ...")
    docs = extract_corpus_from_burdoc(burdoc_json)
    print(f"✅ Found {len(docs)} pages to chunk")

    texts, metadatas, ids = [], [], []

    for page in docs:
        pnum = page["page"]
        txt = page["text"] or ""
        chunks = chunk_text(txt, chunk_size=args.chunk_size, overlap=args.overlap)

        for i, c in enumerate(chunks):
            ids.append(f"{burdoc_json.name}::p{pnum}::c{i}")
            metadatas.append({
                "source": str(burdoc_json),
                "page": pnum,
                "chunk_index": i
            })
            texts.append(c)

    print(f"🧩 Total text chunks: {len(texts)}")
    if not texts:
        print("⚠️ No text found in document, exiting.")
        return

    print(f"🔍 Loading embedding model: {args.model}")
    model = SentenceTransformer(args.model)
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    os.makedirs(args.index_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(args.index_dir, "index.faiss"))
    with open(os.path.join(args.index_dir, "metadatas.pkl"), "wb") as f:
        pickle.dump({"ids": ids, "texts": texts, "metadatas": metadatas}, f)

    print(f"✅ FAISS index and metadata written to: {args.index_dir}")


if __name__ == "__main__":
    main()
