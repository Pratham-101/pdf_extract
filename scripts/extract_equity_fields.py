#!/usr/bin/env python3
"""
Lightweight heuristic extractor for finance items from burdoc JSON.
Usage: python scripts/extract_equity_fields.py <burdoc_json> <out_json>
Produces a small JSON with keys: fund_name, report_date, NAV, AUM, ISIN, holdings (list).
This is heuristic — if something is missed, re-run with ML table support or refine regexes.
"""
import sys, json, re
from pathlib import Path

def load_json(path):
    return json.load(open(path, 'r', encoding='utf-8'))

def gather_text_items(bur):
    texts = []
    # burdoc JSON layout usually has 'content' -> pages -> list of blocks each with 'text' or 'block_text'
    content = bur.get('content') or {}
    for pnum, blocks in content.items():
        for b in blocks:
            # block_text (long blocks) else 'text'
            if 'block_text' in b and b['block_text']:
                texts.append((int(pnum), b['block_text']))
            elif 'text' in b and b['text']:
                texts.append((int(pnum), b['text']))
            # also items lists
            for key in ('items','elements','lines'):
                if key in b:
                    for el in b.get(key, []):
                        t = el.get('text') or el.get('block_text') or el.get('spans') and ' '.join(s.get('text','') for s in el.get('spans',[]))
                        if t:
                            texts.append((int(pnum), t))
    return texts

def find_field(patterns, corpus):
    for pat in patterns:
        rx = re.compile(pat, re.I)
        for _, t in corpus:
            m = rx.search(t)
            if m:
                return m.group(1).strip()
    return None

def extract_holdings(corpus):
    # heuristic: lines containing a ticker-like token + % (weight) and maybe a number (mkt value)
    holdings = []
    # flattened lines
    for page, line in corpus:
        # collapse multiple spaces
        s = re.sub(r'\s{2,}', ' ', line).strip()
        # pattern attempts:
        # 1) TICKER NAME ... xx.x% ... number
        m = re.search(r'\b([A-Z]{2,6})\b[^\n\r]{0,80}?([0-9]{1,3}(?:\.[0-9]+)?)\s*%[^\d\n\r]{0,6}([0-9\.,]+)?', s)
        if m:
            ticker = m.group(1)
            weight = m.group(2)
            mval = m.group(3) or ''
            # try to capture a name by taking preceding/following words around ticker
            name = s.replace(ticker, '').split(str(weight)+'%')[0].strip()
            if len(name) > 0 and len(name) < 120:
                name = re.sub(r'\s{2,}', ' ', name).strip()
            else:
                name = ''
            holdings.append({'ticker': ticker, 'name': name, 'weight_percent': weight, 'market_value': mval, 'page': page, 'raw': s})
            continue
        # 2) Lines with % but no ticker — maybe name + % + mkt value
        m2 = re.search(r'([A-Za-z\&\.\- ]{3,80}?)\s+([0-9]{1,3}(?:\.[0-9]+)?)\s*%\s+([0-9\.,]+)?', s)
        if m2:
            name = m2.group(1).strip()
            weight = m2.group(2)
            mval = m2.group(3) or ''
            holdings.append({'ticker': '', 'name': name, 'weight_percent': weight, 'market_value': mval, 'page': page, 'raw': s})
    # de-duplicate similar raws
    seen = set()
    dedup = []
    for h in holdings:
        key = (h['ticker'], h['name'], h['weight_percent'], h['market_value'])
        if key in seen: continue
        seen.add(key)
        dedup.append(h)
    return dedup

def main():
    if len(sys.argv) < 3:
        print("Usage: python scripts/extract_equity_fields.py <burdoc_json> <out_json>")
        sys.exit(1)
    inpath = Path(sys.argv[1])
    outpath = Path(sys.argv[2])
    bur = load_json(inpath)
    corpus = gather_text_items(bur)

    # patterns: capture group 1 is the value
    fund_name = find_field([
        r'^(?:Fund Name|Fund:)\s*[:\-]?\s*(.+)$',
        r'^(?:Scheme Name|Scheme:)\s*[:\-]?\s*(.+)$',
        r'^(.*?Fund.*?)(?:$|\n)'
    ], corpus) or bur.get('metadata',{}).get('title')

    report_date = find_field([
        r'Report Date\s*[:\-]\s*([A-Za-z0-9 ,\-]+)',
        r'Date\s*[:\-]\s*([A-Za-z0-9 ,\-]+)',
        r'As of\s*[:\-]\s*([A-Za-z0-9 ,\-]+)',
        r'(\d{1,2}\s+[A-Za-z]{3,}\s+\d{4})'
    ], corpus)

    nav = find_field([
        r'NAV\s*[:\-]?\s*([0-9\.,]+)',
        r'Net Asset Value\s*[:\-]?\s*([0-9\.,]+)'
    ], corpus)

    aum = find_field([
        r'AUM\s*[:\-]?\s*([0-9\.,]+)',
        r'Assets under management\s*[:\-]?\s*([0-9\.,]+)',
        r'\bAUM\b[^\d]{0,6}([0-9\.,]+)'
    ], corpus)

    isin = find_field([
        r'ISIN\s*[:\-]?\s*([A-Z0-9]{10,})',
        r'ISIN[:\s]+([A-Z0-9]+)'
    ], corpus)

    holdings = extract_holdings(corpus)

    out = {
        'source_file': str(inpath),
        'fund_name': fund_name,
        'report_date': report_date,
        'NAV': nav,
        'AUM': aum,
        'ISIN': isin,
        'holdings': holdings,
        'notes': 'Heuristic extraction from burdoc JSON. If holdings are missing, try re-running burdoc with ML table extraction enabled.'
    }

    outpath.parent.mkdir(parents=True, exist_ok=True)
    open(outpath, 'w', encoding='utf-8').write(json.dumps(out, indent=2, ensure_ascii=False))
    print(f'Wrote: {outpath}')

if __name__ == '__main__':
    main()

