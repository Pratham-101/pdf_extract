#!/usr/bin/env python3
"""
scripts/ingest_to_chroma.py

Usage:
  python scripts/ingest_to_chroma.py outputs/escorts_agm.json --collection escorts_agm --persist_dir chroma_db --model all-MiniLM-L6-v2
"""
import json
import argparse
from pathlib import Path
from typing import List
from sentence_transformers import SentenceTransformer
import chromadb

# try importing Settings (older API). If unavailable, we'll handle in try/except below.
try:
    from chromadb.config import Settings  # type: ignore
except Exception:
    Settings = None  # type: ignore

# -------- simple chunker --------
def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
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

def extract_corpus_from_burdoc(burdoc_json_path: Path):
    j = json.load(open(burdoc_json_path, "r", encoding="utf-8"))
    docs = []
    # burdoc structure often has top-level 'content' with pages
    content = j.get("content") or j.get("pages") or {}
    if isinstance(content, dict):
        # iterate pages sorted by page num
        for pnum_str in sorted(content.keys(), key=lambda x: int(x)):
            page_blocks = content[pnum_str]
            page_num = int(pnum_str)
            # accumulate text from blocks and tables
            page_texts = []
            for block in page_blocks:
                t = block.get("text") or block.get("block_text") or ""
                if t:
                    page_texts.append(t)
                # tables might be represented as 'table' or similar
                if "table" in block:
                    tbl = block["table"]
                    if isinstance(tbl, list):
                        rows = []
                        for r in tbl:
                            if isinstance(r, list):
                                rows.append(" | ".join(map(str, r)))
                            else:
                                rows.append(str(r))
                        page_texts.append("\n".join(rows))
                if "items" in block and isinstance(block["items"], list):
                    for it in block["items"]:
                        text = it.get("text") or it.get("block_text") or ""
                        if text:
                            page_texts.append(text)
            page_text = "\n".join(page_texts).strip()
            docs.append({"page": page_num, "text": page_text})
    else:
        # fallback: try to read top-level 'text' fields
        bigtext = j.get("text") or j.get("raw_text") or ""
        docs.append({"page": 0, "text": bigtext})
    return docs

def create_chroma_client(persist_dir: str):
    """
    Try to create a persistent chroma client with duckdb+parquet.
    If the installed chromadb rejects legacy Settings, fall back to an in-memory client.
    Returns: client, used_persistent_flag (bool)
    """
    # first try legacy Settings approach if Settings available
    if Settings is not None:
        try:
            client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=persist_dir))
            print("Chroma: created persistent client (duckdb+parquet).")
            return client, True
        except Exception as e:
            print("Chroma: persistent Settings rejected or failed:", type(e).__name__, e)
    # try simple client() constructor (newer API)
    try:
        client = chromadb.Client()
        # some versions accept Settings passed in differently; we tried that above.
        print("Chroma: created default client (in-memory or new default).")
        return client, False
    except Exception as e:
        raise RuntimeError(f"Failed to create a Chroma client: {e}")

def get_or_create_collection_robust(client, name: str, metadata: dict):
    """
    Attempt to create or get a collection in a way that works across chroma versions.
    """
    try:
        # preferred helper if available
        collection = client.get_or_create_collection(name=name, metadata=metadata)
        return collection
    except Exception:
        # try explicit create/get alternatives
        try:
            collection = client.create_collection(name=name, metadata=metadata)
            return collection
        except Exception:
            try:
                collection = client.get_collection(name)
                return collection
            except Exception as e:
                raise RuntimeError(f"Could not get or create collection '{name}': {e}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("burdoc_json")
    ap.add_argument("--collection", default="default_docs")
    ap.add_argument("--persist_dir", default="chroma_db")
    ap.add_argument("--model", default="all-MiniLM-L6-v2")  # light model
    ap.add_argument("--chunk_size", type=int, default=1000)
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--top_k", type=int, default=5)
    args = ap.parse_args()

    burdoc_json = Path(args.burdoc_json)
    assert burdoc_json.exists(), f"{burdoc_json} not found"

    print("Loading corpus from", burdoc_json)
    docs = extract_corpus_from_burdoc(burdoc_json)
    print(f"Found {len(docs)} pages to chunk")

    # expand pages into chunks
    chunk_texts = []
    metadatas = []
    ids = []
    for page in docs:
        pnum = page["page"]
        txt = page["text"] or ""
        chunks = chunk_text(txt, chunk_size=args.chunk_size, overlap=args.overlap)
        for i, c in enumerate(chunks):
            ids.append(f"{burdoc_json.name}::p{pnum}::c{i}")
            metadatas.append({"source": str(burdoc_json), "page": pnum, "chunk_index": i})
            chunk_texts.append(c)

    print(f"Total chunks: {len(chunk_texts)}")
    if len(chunk_texts) == 0:
        print("No chunks were produced. Exiting.")
        return

    # create embeddings
    print("Loading embedding model:", args.model)
    model = SentenceTransformer(args.model)
    embeddings = model.encode(chunk_texts, show_progress_bar=True, convert_to_numpy=True)

    # init chroma client (try persistent then fallback)
    client, used_persistent = create_chroma_client(args.persist_dir)

    # get or create collection in a robust way
    collection = get_or_create_collection_robust(client, name=args.collection, metadata={"source": str(burdoc_json)})

    # delete previous docs in collection with same ids (idempotent)
    try:
        # some chroma versions' collection.get() expects different params; guard it.
        try:
            existing = collection.get(ids=ids)
            if existing and existing.get("ids"):
                collection.delete(ids=ids)
        except Exception:
            # attempt a more general delete (some versions accept where or metadata filters)
            try:
                collection.delete(ids=ids)
            except Exception:
                pass
    except Exception:
        # ignore deletion errors but print a note
        print("Warning: could not delete pre-existing ids (non-fatal).")

    print("Adding to chroma collection:", args.collection)
    # embeddings -> list
    try:
        emb_list = embeddings.tolist()
    except Exception:
        # fallback: convert element-wise
        emb_list = [list(map(float, e)) for e in embeddings]

    # add documents
    try:
        collection.add(ids=ids, documents=chunk_texts, metadatas=metadatas, embeddings=emb_list)
    except Exception as e:
        raise RuntimeError(f"Failed to add documents to collection: {e}")

    # try to persist (if supported)
    try:
        client.persist()
        if used_persistent:
            print("Ingested and persisted to:", args.persist_dir)
        else:
            print("Ingested (client.persist() called if supported).")
    except Exception:
        # some in-memory clients don't implement persist()
        if used_persistent:
            print("Warning: client reported persistent mode but persist() failed.")
        else:
            print("Note: running with an in-memory Chroma client (no durable persistence).")

if __name__ == "__main__":
    main()
