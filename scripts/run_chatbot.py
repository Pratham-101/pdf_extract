#!/usr/bin/env python3
"""
scripts/run_chatbot.py
Usage:
  python scripts/run_chatbot.py --collection escorts_agm --persist_dir chroma_db --threshold 0.70 --model all-MiniLM-L6-v2 --host 0.0.0.0 --port 7860
This script starts a Gradio UI. It returns extractive answers (concatenated source chunks).
"""
import argparse, os, textwrap
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import gradio as gr

def setup_client(persist_dir):
    client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=persist_dir))
    return client

def answer_query(collection, model, query, top_k=5, threshold=0.7):
    # embed query
    q_emb = model.encode([query], convert_to_numpy=True)[0]
    res = collection.query(query_embeddings=[q_emb.tolist()], n_results=top_k, include=["documents","metadatas","distances"])
    if not res or not res.get("distances"):
        return ("No results.", [])
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    # distance -> similarity (assume distances are cosine distance in [0,2] or [0,1]; we'll clamp)
    # Many chroma setups return cosine distance in [0,2] (but typical is [0,1]). We'll set similarity = 1 - min(max(dist,0),1)
    sims = [1.0 - max(0.0, min(1.0, d)) for d in dists]

    # find best
    best_idx = max(range(len(sims)), key=lambda i: sims[i])
    best_sim = sims[best_idx]

    # if below threshold, refuse to answer
    if best_sim < threshold:
        return (f"Couldn't find a confident answer (best similarity {best_sim:.2f} < threshold {threshold}). I will not guess.", [])

    # build extractive answer from top results (only those >= threshold*0.9 of best maybe)
    chosen_texts = []
    sources = []
    for i, sim in enumerate(sims):
        if sim >= threshold * 0.9:  # include near-top items
            chosen_texts.append(f"[page {metas[i].get('page')}] {docs[i]}")
            sources.append({"page": metas[i].get("page"), "id": metas[i].get("source"), "sim": sim})
    answer = "\n\n".join(chosen_texts)
    # optionally trim answer length
    if len(answer) > 4000:
        answer = answer[:3900] + "\n\n...[truncated]"
    return (answer, sources)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", default="default_docs")
    ap.add_argument("--persist_dir", default="chroma_db")
    ap.add_argument("--model", default="all-MiniLM-L6-v2")
    ap.add_argument("--threshold", type=float, default=0.70)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    print("Loading embedding model:", args.model)
    model = SentenceTransformer(args.model)

    client = setup_client(args.persist_dir)
    collection = client.get_collection(name=args.collection)

    def query_fn(q):
        answer, sources = answer_query(collection, model, q, top_k=5, threshold=args.threshold)
        # format sources for display
        if sources:
            src_lines = [f"page {s['page']} (sim {s['sim']:.2f})" for s in sources]
            footer = "\n\nSources: " + ", ".join(src_lines)
        else:
            footer = "\n\nNo high-confidence sources found."
        return answer + footer

    with gr.Blocks() as demo:
        gr.Markdown("# PDF Q&A — extractive (no LLM) ✅")
        q = gr.Textbox(label="Ask a question about the PDF", lines=2, placeholder="e.g. What was Apollo Hospital Nifty-50 value?")
        out = gr.Textbox(label="Answer (extractive)", lines=12)
        btn = gr.Button("Ask")
        btn.click(fn=query_fn, inputs=q, outputs=out)
        demo.launch(server_name=args.host, server_port=args.port)

if __name__ == "__main__":
    main()
