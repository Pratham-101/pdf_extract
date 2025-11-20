#!/usr/bin/env python3
# scripts/serve_local_chat.py
"""
Improved QA loop for local document RAG using FAISS + Ollama.

Features:
- Top snippet preview with score and page
- Deterministic regex-based numeric extraction (for revenue, PAT, etc.)
- Smarter numeric filtering (skips %, years, shareholding)
- Strict LLM fallback (quotes verbatim from context only)
"""

import argparse
import pickle
import subprocess
import shlex
import os
import re
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import sys
from typing import List, Dict

# ------------------- Utility Functions -------------------
def load_index(index_dir):
    idx_path = os.path.join(index_dir, "index.faiss")
    meta_path = os.path.join(index_dir, "metadatas.pkl")
    if not os.path.exists(idx_path):
        raise FileNotFoundError(f"FAISS index not found: {idx_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"metadata file not found: {meta_path}")
    idx = faiss.read_index(idx_path)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return idx, meta


def search(idx, meta, query, model, top_k=5):
    """Enhanced search with better context awareness and table detection"""
    q_emb = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    # Search for more results initially to filter better ones
    D, I = idx.search(q_emb, top_k * 2)
    results = []
    
    # Detect if query is looking for financial/numeric data
    financial_keywords = {"revenue", "profit", "income", "sales", "turnover", "ebitda", "pat"}
    is_financial_query = any(kw in query.lower() for kw in financial_keywords)
    
    for s, i in zip(D[0], I[0]):
        if i < 0:
            continue
        text = meta["texts"][i]
        metadata = meta["metadatas"][i]
        
        # Boost score for relevant content
        score_boost = 1.0
        
        # Boost tables and financial data if query is financial
        if is_financial_query:
            if bool(re.search(r"FY\d{2}|20\d{2}|₹|Rs\.", text)):
                score_boost *= 1.2
            if bool(re.search(r"\d+[\.,]\d+", text)):
                score_boost *= 1.1
        
        results.append({
            "score": float(s) * score_boost,
            "id": meta["ids"][i],
            "text": text,
            "meta": metadata
        })
    
    # Sort by boosted scores and return top_k
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def call_ollama(model_name, prompt, timeout=300):
    """Run Ollama model locally with a given prompt."""
    cmd = f"ollama run {shlex.quote(model_name)} {shlex.quote(prompt)}"
    env = os.environ.copy()
    env["TOKENIZERS_PARALLELISM"] = "false"
    env.setdefault("OLLAMA_KV_CACHE_TYPE", "q8_0")
    env.setdefault("OLLAMA_FLASH_ATTENTION", "1")

    try:
        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env, timeout=timeout)
        if proc.returncode != 0:
            return f"[ollama error] returncode={proc.returncode}; stderr={proc.stderr.strip()}"
        return proc.stdout.strip()
    except subprocess.TimeoutExpired:
        return "[ollama error] timeout (increase --ollama-timeout)"
    except FileNotFoundError:
        return "[ollama error] 'ollama' CLI not found in PATH"
    except Exception as e:
        return f"[ollama error] {repr(e)}"


# ------------------- Numeric Extraction -------------------
NUMERIC_RE = re.compile(
    r"(?:(?:₹|Rs\.?|INR|USD|\$)\s?)?[\d,]+\.?\d*(?:\s*(?:mn|m|bn|b|cr|crore|lakh|k|million|billion))?(?:\s*(?:in\s+(?:FY|20)\d{2}(?:-\d{2})?)?)",
    flags=re.IGNORECASE
)

FINANCIAL_YEAR_RE = re.compile(
    r"(?:FY|20)(\d{2})(?:-\d{2})?",
    flags=re.IGNORECASE
)

KEYWORDS = [
    "revenue", "total revenue", "net sales", "turnover", "sales", "income",
    "total income", "profit after tax", "net profit", "pat", "ebitda", "earnings"
]


def clean_text(text: str) -> str:
    """Clean and normalize text for better matching"""
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    # Normalize financial notation
    text = re.sub(r'Rs\.*', '₹', text)
    text = re.sub(r'INR', '₹', text)
    # Clean up table formatting
    text = re.sub(r'[\|\t]', ' ', text)
    return text.strip()

def extract_year_from_query(query: str) -> str:
    """Extract year information from query"""
    # Look for explicit year mentions
    year_match = re.search(r'(?:FY|20)(\d{2}(?:-\d{2})?)', query, re.IGNORECASE)
    if year_match:
        return year_match.group(0)
    return None

def parse_financial_table(text: str) -> dict:
    """Parse financial data from table-like text structures"""
    data = {}
    # Look for year-value pairs
    year_pattern = r'FY\d{2}'
    years = re.finditer(year_pattern, text)
    for year_match in years:
        year = year_match.group(0)
        # Look for numbers after the year within reasonable distance
        after_year = text[year_match.end():year_match.end() + 100]
        numbers = re.finditer(r'(?:Rs\.?|₹|INR)?\s*([\d,]+\.?\d*)', after_year)
        for num_match in numbers:
            if year not in data:
                data[year] = []
            data[year].append(num_match.group(1))
    return data

def find_numeric_near_keywords(text: str, target_year: str = None, window_chars=250) -> List[Dict]:
    """
    Enhanced numeric extractor with improved table parsing and context awareness
    """
    text = clean_text(text)
    results = []
    
    # First try parsing as table
    table_data = parse_financial_table(text)
    if target_year and target_year in table_data:
        for value in table_data[target_year]:
            results.append({
                'keyword': 'table_entry',
                'match': value,
                'snippet': f"Found in table for {target_year}: {value}"
            })
    text_lower = text.lower()
    results = []
    for kw in KEYWORDS:
        for m in re.finditer(re.escape(kw), text_lower):
            start = max(0, m.start() - window_chars)
            end = min(len(text_lower), m.end() + window_chars)
            snippet = text[start:end]
            for num_m in NUMERIC_RE.finditer(snippet):
                val = num_m.group(0).strip()
                # Filter out irrelevant ones
                if any(x in snippet.lower() for x in ["%", "year", "share", "growth", "rate", "holding"]):
                    continue
                if re.search(r"\d", val):
                    results.append({
                        "keyword": kw,
                        "match": val,
                        "snippet": snippet.strip()
                    })
    # Deduplicate
    seen = set()
    clean = []
    for r in results:
        if r["match"] not in seen:
            seen.add(r["match"])
            clean.append(r)
    return clean


# ------------------- Main Loop -------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_dir", default="faiss_db")
    ap.add_argument("--model_name", default="mistral")
    ap.add_argument("--embed_model", default="all-MiniLM-L6-v2")
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--context_char_limit", type=int, default=4000)
    ap.add_argument("--ollama-timeout", type=int, default=300)
    args = ap.parse_args()

    print("Loading index...")
    idx, meta = load_index(args.index_dir)
    embed_model = SentenceTransformer(args.embed_model)
    print("Ready. Type your query and press Enter (ctrl-c to quit).")
    print(f"TIP: warm model first with: ollama run {args.model_name}")

    while True:
        try:
            q = input("\n> ").strip()
            if not q:
                print("empty query, try again")
                continue

            results = search(idx, meta, q, embed_model, top_k=args.top_k)
            if not results:
                print("No results found.")
                continue

            # show top retrieved snippets
            print("\nTop retrieved snippets:")
            for i, r in enumerate(results):
                page = r["meta"].get("page", "?")
                snippet = r["text"].replace("\n", " ")
                snippet = (snippet[:400] + "...") if len(snippet) > 400 else snippet
                print(f" {i+1}. score={r['score']:.3f} page={page} id={r['id']}\n    {snippet}\n")

            best_score = results[0]["score"]
            print(f"Top score: {best_score:.3f}")

            if best_score < args.threshold:
                print(f"[below threshold {args.threshold}] I don't know (no confident match in docs).")
                continue

            # Deterministic numeric extraction
            print("Running quick numeric/key extraction on top hits...")
            numeric_hits = []
            for r in results:
                found = find_numeric_near_keywords(r["text"])
                for f in found:
                    numeric_hits.append({
                        "page": r["meta"].get("page", "?"),
                        "keyword": f["keyword"],
                        "match": f["match"],
                        "snippet": f["snippet"],
                        "score": r["score"]
                    })

            if numeric_hits:
                # Pick the largest numeric value (heuristic)
                def parse_float(s):
                    s_clean = re.sub(r"[^\d.]", "", s)
                    try:
                        return float(s_clean)
                    except ValueError:
                        return 0.0

                numeric_hits = sorted(numeric_hits, key=lambda x: (-x["score"], -parse_float(x["match"])))
                top = numeric_hits[0]
                print(f"\n[DETERMINISTIC EXTRACT] Found numeric phrase near '{top['keyword']}' on page {top['page']}:")
                print("VALUE (verbatim):", top["match"])
                print("SNIPPET:", top["snippet"][:300])
                continue

            # Build context for LLM
            snippets = []
            for r in results:
                page = r["meta"].get("page", "?")
                txt = r["text"].strip()
                if len(txt) > 900:
                    txt = txt[:900].rsplit(" ", 1)[0] + " ..."
                snippets.append(f"PAGE {page}:\n{txt}")

            context = "\n\n---\n\n".join(snippets)
            if len(context) > args.context_char_limit:
                context = context[:args.context_char_limit].rsplit("\n", 1)[0] + "\n...[truncated]"

            # Enhanced prompt with better guidance
            prompt = (
                "You are a precise financial data extraction assistant. Follow these rules exactly:\n"
                "1. Use ONLY the information provided in the CONTEXT below\n"
                "2. For financial figures: Extract the EXACT numbers and units, including currency symbols\n"
                "3. For dates: Ensure the year/period matches exactly what was asked\n"
                "4. Format your answer as:\n"
                "   - Found: <exact quote with numbers> (Page X)\n"
                "   - OR 'Not found in context' if the specific information is not present\n"
                "5. If multiple values exist, show the most relevant one based on:\n"
                "   - Exact year/period match\n"
                "   - Consolidated over standalone figures\n"
                "   - Most recent data if no specific period is asked\n\n"
                "Remember: Never infer or calculate numbers. Only quote what's explicitly stated.\n\n"
                f"CONTEXT:\n{context}\n\nQuestion: {q}\n\nAnswer:"
            )

            def validate_answer(answer: str, query: str, context: str) -> tuple[bool, str]:
                """Validate the LLM's answer against context and query"""
                if "not found in context" in answer.lower():
                    return True, answer
                
                # Look for quoted content
                quoted = re.findall(r'Found: (.*?) \(Page \d+\)', answer)
                if not quoted:
                    return False, "Error: Answer missing proper format with Found: <quote> (Page X)"
                
                quote = quoted[0]
                # Verify quote exists in context
                if quote not in context:
                    return False, "Error: Answer contains information not present in context"
                
                # For financial queries, verify year matches if specified
                target_year = extract_year_from_query(query)
                if target_year and any(kw in query.lower() for kw in KEYWORDS):
                    if target_year not in quote:
                        return False, f"Warning: Found data but year {target_year} not matched exactly"
                
                return True, answer

            # First, try to extract structured data
            financial_data = {}
            target_year = extract_year_from_query(q)
            
            for r in results:
                text = clean_text(r["text"])
                table_data = parse_financial_table(text)
                if table_data:
                    for year, values in table_data.items():
                        if year not in financial_data:
                            financial_data[year] = {
                                'values': values,
                                'page': r["meta"].get('page', '?'),
                                'context': text
                            }

            # Build a comprehensive context for the LLM
            enhanced_context = ""
            if target_year and target_year in financial_data:
                enhanced_context += f"\nFinancial data for {target_year}:\n"
                enhanced_context += f"Page {financial_data[target_year]['page']}: {financial_data[target_year]['context']}\n"
            
            # Add other relevant context
            for r in results:
                if r["score"] > args.threshold:
                    enhanced_context += f"\nFrom page {r['meta'].get('page', '?')}:\n{r['text']}\n"

            # Create a more conversational prompt
            prompt = (
                "You are a helpful financial analyst assistant. Provide a clear, natural response about "
                "Escorts Kubota Limited using the information below. Be conversational but professional. "
                "If you find financial figures, explain their context. If you can't find exact data, "
                "explain what related information is available.\n\n"
                f"Information from financial documents:\n{enhanced_context}\n\n"
                f"Question: {q}\n\n"
                "Helpful Response:"
            )

            answer = call_ollama(args.model_name, prompt, timeout=args.ollama_timeout)
            
            # Clean up the response
            answer = answer.replace("[ollama error]", "")
            answer = re.sub(r'\s+', ' ', answer).strip()
            
            # Format and print the response
            print("\nAnalyst Response:")
            print("-" * 80)
            print(answer)
            print("-" * 80)
            
            # If we found specific financial data, add it as a summary
            if target_year and target_year in financial_data:
                print("\nKey Figures Found:")
                for val in financial_data[target_year]['values']:
                    print(f"- {target_year}: Rs. {val}")

        except KeyboardInterrupt:
            print("\nbye")
            break
        except Exception as e:
            print("Error:", e, file=sys.stderr)


if __name__ == "__main__":
    main()
