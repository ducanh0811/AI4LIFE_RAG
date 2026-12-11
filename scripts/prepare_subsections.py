"""Convert Data-AI4I-Hackathon-subsections.md to prepared-chunks-v1 (no LLM, schema unchanged).

Run (needs the tokenizer, so inside the worker image):
  docker exec -i ai4life-worker-1 python - /app/data/Data-AI4I-Hackathon-subsections.md 0 \
      /app/data/Data-AI4I-Hackathon-subsections.chunks.json < scripts/prepare_subsections.py
Args: SOURCE [MAX_TOKENS=0] [OUTPUT=/tmp/subsections.chunks.json]
Each "## / ### Section" block is exactly one chunk. MAX_TOKENS>0 optionally splits longer blocks (off by default).
Chunk text is always the exact source span (required by NormalizedDocumentRequest).
"""
import re, json, sys, hashlib, collections, statistics
from packages.modules.ingestion.api.schemas import NormalizedDocumentRequest
from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.services.chunking.token_counter import QwenTokenizerCounter
from packages.modules.ingestion.services.chunking.prepared import load_prepared_chunks
from packages.modules.ingestion.domain.chunking import NormalizedText

SRC = sys.argv[1]; MAXTOK = int(sys.argv[2]) if len(sys.argv) > 2 else 0  # 0 = never split: one chunk per section
t = open(SRC, encoding='utf-8-sig').read()
digest = hashlib.sha256(t.encode()).hexdigest()
counter = QwenTokenizerCounter.from_settings(Settings())
H = list(re.finditer(r'^(#{2,3}) Section ([\d.]+): ?(.*)\n<!-- (.*?) -->\n', t, re.M))

def pages(s):
    m = re.match(r'(\d+)(?:[–-](\d+))?', s.strip())
    a = int(m.group(1)); b = int(m.group(2) or a); return list(range(a, b + 1))

def split_span(s, e):
    """Split [s,e) on line boundaries so each piece <= MAXTOK tokens; spans stay exact."""
    if MAXTOK <= 0 or counter.count(t[s:e]) <= MAXTOK: return [(s, e)]
    lines = [(m.start(), m.end()) for m in re.finditer(r'[^\n]*\n?', t[s:e]) if m.end() > m.start()]
    out, cs, ce = [], None, None
    for a, b in lines:
        a += s; b += s
        if cs is None: cs, ce = a, b; continue
        if counter.count(t[cs:b].strip()) > MAXTOK: out.append((cs, ce)); cs, ce = a, b
        else: ce = b
    if cs is not None: out.append((cs, ce))
    return out

chunks = []; over = 0
for i, m in enumerate(H):
    meta = dict(kv.split(': ', 1) for kv in m.group(4).split(' | '))
    end = H[i + 1].start() if i + 1 < len(H) else len(t)
    s, e = m.end(), end
    body = t[s:e]; s += len(body) - len(body.lstrip()); e -= len(body) - len(body.rstrip())
    if e <= s: continue
    title = re.sub(r'^#+\s*', '', m.group(3)).strip() or meta['parent']
    parent = meta['parent'].strip(); hp = [parent] if parent == title else [parent, title]
    sec_id = hashlib.sha256(f"{meta['id']}".encode()).hexdigest()
    for part, (a, b) in enumerate(split_span(s, e)):
        txt = t[a:b]
        if not txt.strip(): continue
        # tighten to exact stripped span
        a += len(txt) - len(txt.lstrip()); b -= len(txt) - len(txt.rstrip()); txt = t[a:b]
        tok = counter.count(txt)
        kws=[]
        def add(w):
            w=w.strip()
            if w and len(w)<=160 and w.casefold() not in {k.casefold() for k in kws} and len(kws)<7: kws.append(w)
        add(title[:100])
        for w in re.findall(r'\w[\w\-/+.]*', title): 
            if len(w)>3: add(w)
        for w,_ in collections.Counter(re.findall(r'\w{4,}', txt.lower())).most_common(30):
            if len(kws)>=5: break
            add(w)
        for w in ['mạng truyền thông công nghiệp', 'bus trường', 'giáo trình']:
            if len(kws)<3: add(w)
        plain = re.sub(r'[>#*`|]', '', txt).strip().replace('\n', ' ')
        chunks.append(dict(text=txt, start_offset=a, end_offset=b, title=title[:240],
            summary=(plain[:300] or title), keywords=kws[:7], heading_path=hp, content_type='prose',
            token_count=tok, context_prefix=None, provenance={'source_start': a, 'source_end': b},
            metadata={'semantic_section_id': sec_id, 'pages': pages(meta['pdf_pages']),
                      'subsection_id': meta['id'], 'part': part,
                      'semantic_section': {'title': title, 'summary': plain[:300] or title, 'keywords': kws[:7], 'metadata_status': 'generated'}}))
doc = NormalizedDocumentRequest.model_validate({'format': 'prepared-chunks-v1', 'text': t, 'source_hash': digest,
    'original_source_uri': 'local://Data-AI4I-Hackathon-subsections.md', 'prepared_chunks': chunks,
    'preparation': {'model': 'deterministic', 'builder': 'subsections-v1'}})
toks = [c['token_count'] for c in chunks]
over=[(c['metadata']['subsection_id'],c['token_count']+counter.count(' > '.join(c['heading_path'])+' Tóm tắt: '+c['summary']+' Từ khóa: '+', '.join(c['keywords']))+8) for c in chunks]
over=[o for o in over if o[1]>1200]
print('sections',len(H),'chunks',len(chunks),'est search_text >1200:',over)
print('VALID chunks', len(chunks), 'tokens min/med/max', min(toks), statistics.median(toks), max(toks), '>1200:', sum(x > 1200 for x in toks))
open(sys.argv[3] if len(sys.argv) > 3 else '/tmp/subsections.chunks.json', 'w').write(doc.model_dump_json())
print('kw dup/bad check ok; sample:', json.dumps(chunks[60], ensure_ascii=False)[:700])
