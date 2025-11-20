#!/usr/bin/env python3
"""
extract_equity_report.py

Usage:
  python scripts/extract_equity_report.py <burdoc_json> <out_prefix>

Example:
  python scripts/extract_equity_report.py outputs/kotak_daily_21Jan2025.json outputs/kotak_daily

Produces:
  <out_prefix>_fulltext.txt          -- full concatenated text
  <out_prefix>_structured.json       -- pages, headings, items, tables (best-effort)
  <out_prefix>_numbers_facts.json    -- found numeric facts with context (EBITDA, EPS, Revenue, Index values)
  outputs/tables_<pdfstem>_*.csv     -- CSV exports for detected table blocks (if any)
  <out_prefix>_summary.json          -- short metadata (title, detected companies, recommendations, target prices)
Notes:
  - This is heuristics-first; it consumes Burdoc JSON output (which you already produce).
  - It attempts to preserve page/index positions so downstream QA/chat can point to exact page.
"""
import sys, json, re, csv, pathlib, html
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path

NUM_REGEX = r'(?:(?:₹|Rs\.?|INR|USD|€|\$)\s*)?[0-9]{1,3}(?:[,\.][0-9]{3})*(?:[\.][0-9]+)?(?:\s*(?:bn|billion|mn|m|cr|crore|k)?)?'
PERCENT_REGEX = r'[0-9]{1,3}(?:\.[0-9]+)?\s*%'

# domain keywords for facts
FACT_KEYWORDS = [
    'ebitda','ebit','revenue','net sales','net sales','operating profit',
    'profit after tax','pat','eps','earnings per share','target price',
    'price target','recommendation','rating','buy','sell','add','reduce','hold',
    'market cap','market-cap','market capitalisation','market capitalization',
    'index','nifty','sensex','benchmark'
]

RE_FACT_CONTEXT = re.compile(r'(?:(?:' + '|'.join(map(re.escape, FACT_KEYWORDS)) + r').{0,80}?)(' + NUM_REGEX + r'|' + PERCENT_REGEX + r')', re.I)
RE_ANY_NUMBER = re.compile(r'(' + NUM_REGEX + r'|' + PERCENT_REGEX + r')', re.I)
RE_TICKER_LIKE = re.compile(r'\b[A-Z]{2,5}\b')  # loose ticker guess

def load_burdoc_json(path):
    return json.load(open(path, 'r', encoding='utf-8'))

def collect_page_items(burdoc):
    pages = defaultdict(list)
    content = burdoc.get('content') or {}
    for pnum, blocks in content.items():
        try:
            page_no = int(pnum)
        except:
            # sometimes keys are strings like "1"
            page_no = int(str(pnum))
        if not isinstance(blocks, list):
            continue
        for b in blocks:
            text = ''
            if 'block_text' in b and b['block_text']:
                text = b['block_text']
            elif 'text' in b and b['text']:
                text = b['text']
            else:
                # try spans
                if 'items' in b:
                    text = ' '.join([it.get('text','') for it in b.get('items',[]) if it.get('text')])
                elif 'spans' in b:
                    text = ' '.join([s.get('text','') for s in b.get('spans',[]) if s.get('text')])
            if text and text.strip():
                pages[page_no].append({
                    'text': text.strip(),
                    'size': b.get('size'),
                    'assigned_heading': b.get('assigned_heading'),
                    'raw': b
                })
    return pages

def build_full_text(pages):
    lines = []
    for p in sorted(pages):
        lines.append(f'--- PAGE {p} ---')
        for it in pages[p]:
            lines.append(it['text'])
    return "\n".join(lines)

def detect_headings(pages):
    headings = []
    for p in sorted(pages):
        for it in pages[p]:
            if it.get('assigned_heading'):
                headings.append({'page': p, 'heading': it['text'], 'level': it['assigned_heading']})
    return headings

def find_recommendations_and_targets(full_text):
    recommendations = []
    # simple rating words
    for m in re.finditer(r'\b(BUY|SELL|ADD|REDUCE|HOLD|OUTPERFORM|UNDERPERFORM)\b', full_text, re.I):
        # capture some context
        start = max(0, m.start()-80)
        end = min(len(full_text), m.end()+80)
        recommendations.append({'match': m.group(1), 'context': full_text[start:end]})
    # target prices
    targets = []
    for m in re.finditer(r'(?:target price|price target|TP)\s*[:\-\s]?\s*(' + NUM_REGEX + r')', full_text, re.I):
        targets.append({'target': m.group(1), 'context': full_text[max(0,m.start()-80):m.end()+80]})
    return recommendations, targets

def find_companies(full_text):
    # heuristic: titles, occurrences of capitalized words followed by ticker-like or 'Ltd' etc.
    companies = Counter()
    for m in re.finditer(r'\b([A-Z][a-zA-Z&\.\-]{2,60}(?:\s+[A-Z][a-zA-Z&\.\-]{2,60}){0,2})\b', full_text):
        token = m.group(1)
        # filter out common words like 'India Research', 'Source', short words
        if len(token) > 3 and not re.search(r'\b(Source|India|Research|Table|Figure|Page)\b', token):
            companies[token] += 1
    # return top N candidates
    top = [c for c,_ in companies.most_common(50)]
    return top

def extract_number_facts(full_text):
    facts = []
    for m in RE_FACT_CONTEXT.finditer(full_text):
        fullmatch = m.group(0)
        number = m.group(1)
        # find preceding keyword
        snippet_start = max(0, m.start()-60)
        snippet_end = min(len(full_text), m.end()+20)
        snippet = full_text[snippet_start:snippet_end]
        facts.append({'keyword_snippet': snippet, 'number': number})
    # fallback: collect all numbers with local context
    if not facts:
        for m in RE_ANY_NUMBER.finditer(full_text):
            snippet = full_text[max(0,m.start()-40):m.end()+20]
            facts.append({'keyword_snippet': snippet, 'number': m.group(1)})
    return facts

def detect_tables_from_burdoc(burdoc, out_prefix):
    """
    Burdoc may include table-like structures inside page blocks.
    This function extracts contiguous blocks with many numeric tokens and writes CSVs.
    """
    tables_written = []
    content = burdoc.get('content') or {}
    for pnum, blocks in content.items():
        # find list of candidate "rows"
        rows = []
        if not isinstance(blocks, list):
            continue
        for b in blocks:
            txt = b.get('block_text') or b.get('text') or ''
            if not txt: 
                if 'items' in b:
                    txt = ' '.join([it.get('text','') for it in b.get('items',[])])
            # heuristics: if a block contains multiple numeric tokens or pipe-like separators => table-ish
            numbers = RE_ANY_NUMBER.findall(txt)
            if len(numbers) >= 2 or '\t' in txt or '|' in txt:
                rows.append(txt.strip())
            else:
                # small chance that header+rows are split; but we keep contiguous segments
                if rows and txt.strip():
                    # continue accumulation
                    rows.append(txt.strip())
        if rows:
            # write a CSV file per page chunk (best-effort split by newline)
            stem = out_prefix + f"_tables_page{pnum}"
            csv_path = pathlib.Path('outputs') / (Path(out_prefix).name + f"_tables_page{pnum}.csv")
            try:
                with open(csv_path, 'w', newline='', encoding='utf-8') as fh:
                    writer = csv.writer(fh)
                    for r in rows:
                        # try splitting heuristically on 2+ spaces or pipes or tabs
                        cols = [c.strip() for c in re.split(r'\s{2,}|\||\t', r) if c.strip()]
                        if not cols:
                            cols = [r]
                        writer.writerow(cols)
                tables_written.append(str(csv_path))
            except Exception as e:
                pass
    return tables_written

def build_structured_output(pages, headings, tables_written, numbers_facts, recommendations, targets, companies):
    out = {
        'generated_at': datetime.utcnow().isoformat()+'Z',
        'pages': {},
        'headings': headings,
        'tables_written': tables_written,
        'numbers_facts_count': len(numbers_facts),
        'recommendations': recommendations,
        'targets': targets,
        'companies_candidates': companies[:50]
    }
    for p in sorted(pages):
        out['pages'][str(p)] = [{'text': it['text'], 'size': it.get('size'), 'heading': it.get('assigned_heading')} for it in pages[p]]
    return out

def main():
    if len(sys.argv) < 3:
        print("Usage: python scripts/extract_equity_report.py <burdoc_json> <out_prefix>")
        sys.exit(1)
    burdoc_json = Path(sys.argv[1])
    out_prefix = Path(sys.argv[2])
    bur = load_burdoc_json(burdoc_json)
    pages = collect_page_items(bur)
    full_text = build_full_text(pages)
    headings = detect_headings(pages)
    recommendations, targets = find_recommendations_and_targets(full_text)
    companies = find_companies(full_text)
    numbers_facts = extract_number_facts(full_text)
    tables_written = detect_tables_from_burdoc(bur, str(out_prefix))
    # write outputs
    out_dir = out_prefix.parent if out_prefix.parent != Path('.') else Path('.')
    # full text
    ft_path = out_dir / (out_prefix.name + "_fulltext.txt")
    ft_path.write_text(full_text, encoding='utf-8')
    # structured JSON
    structured = build_structured_output(pages, headings, tables_written, numbers_facts, recommendations, targets, companies)
    structured_path = out_dir / (out_prefix.name + "_structured.json")
    structured_path.write_text(json.dumps(structured, indent=2, ensure_ascii=False), encoding='utf-8')
    # numbers facts
    nf_path = out_dir / (out_prefix.name + "_numbers_facts.json")
    nf_path.write_text(json.dumps(numbers_facts, indent=2, ensure_ascii=False), encoding='utf-8')
    # summary
    summary = {
        'title': bur.get('metadata',{}).get('title') or out_prefix.name,
        'authors': bur.get('metadata',{}).get('pdf_metadata',{}).get('author'),
        'detected_companies': companies[:50],
        'recommendations': recommendations,
        'targets': targets,
        'tables': tables_written,
    }
    summary_path = out_dir / (out_prefix.name + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    print("Wrote:")
    print(" -", ft_path)
    print(" -", structured_path)
    print(" -", nf_path)
    print(" -", summary_path)
    if tables_written:
        print("Tables written:", tables_written)

if __name__ == "__main__":
    main()
