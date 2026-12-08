import {escapeHTML as e} from './format.mjs';

export function renderChunkEnrichment(chunk) {
  const m=chunk.metadata||{},enrichment=m.enrichment,section=m.semantic_section;
  if(!enrichment&&!section)return '<p class="muted fine">Chunk này chưa có summary và keywords.</p>';
  return `<p class="muted">Source ${e(m.source_token_count??chunk.token_count??'—')} tokens → Search ${e(m.search_token_count??'—')} tokens · Câu ${e((m.sentence_ids||[]).join(', '))}</p>
    <h4>${e(enrichment?.title||'Enrichment')}</h4><p>${e(enrichment?.summary||enrichment?.status||'Chưa có')}</p><p class="muted">${e((enrichment?.keywords||[]).join(' · '))}</p>
    <details><summary>Semantic section · ${e(section?.title||m.semantic_section_id||'')}</summary><pre>${e(JSON.stringify({section,context_prefix:chunk.context_prefix??m.context_prefix},null,2))}</pre></details>`;
}

export function sourceSpan(text, start, end) {
  const chars = Array.from(text);
  const a = Math.max(0, Math.min(chars.length, start ?? 0));
  const b = Math.max(a, Math.min(chars.length, end ?? a));
  return {before:chars.slice(0,a).join(''), selected:chars.slice(a,b).join(''), after:chars.slice(b).join('')};
}

export function chunkStats(chunks) {
  const counts = chunks.map(c => c.token_count ?? 0);
  return {count:chunks.length, min:counts.length ? Math.min(...counts) : 0,
    mean:counts.length ? counts.reduce((a,b) => a+b,0)/counts.length : 0,
    max:counts.length ? Math.max(...counts) : 0,
    strategies:[...new Set(chunks.map(c => c.metadata?.chunking_strategy).filter(Boolean))].sort()};
}

export function highlightSource(target, text, chunk) {
  const parts = sourceSpan(text, chunk.metadata?.start_offset, chunk.metadata?.end_offset);
  const mark = document.createElement('mark');
  mark.textContent = parts.selected;
  target.replaceChildren(document.createTextNode(parts.before), mark, document.createTextNode(parts.after));
  mark.scrollIntoView({block:'center', behavior:'smooth'});
}
