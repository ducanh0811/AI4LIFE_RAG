import {escapeHTML as e} from './format.mjs';

export function renderChunkEnrichment(chunk) {
  const m=chunk.metadata||{},enrichment=m.enrichment,section=m.semantic_section;
  const summary=enrichment?.summary||m.summary, keywords=enrichment?.keywords||m.keywords||[];
  return `<div class="chunk-meta"><span>${e(m.content_type||'prose')}</span>${m.pages?.length?`<span>Trang ${e(m.pages.join(', '))}</span>`:''}<span>${e(m.source_token_count??chunk.token_count??'—')} tokens nội dung</span>${m.search_token_count!=null?`<span>${e(m.search_token_count)} tokens tìm kiếm</span>`:''}</div>
    ${summary?`<div class="chunk-summary"><h4>Tóm tắt</h4><p>${e(summary)}</p></div>`:'<p class="muted fine">Chunk này chưa có tóm tắt.</p>'}
    ${keywords.length?`<div class="chunk-keywords" aria-label="Keywords">${keywords.map(keyword=>`<span>${e(keyword)}</span>`).join('')}</div>`:''}
    <details><summary>Metadata của chunk</summary><p>${e(enrichment?.title||m.title||'')} · Câu ${e((m.sentence_ids||[]).join(', ')||'—')}</p><pre>${e(JSON.stringify({section,context_prefix:chunk.context_prefix??m.context_prefix},null,2))}</pre></details>`;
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
  // Scroll only the source pane. Selecting a chunk must not move the entire page.
  if (target.getClientRects().length) {
    target.scrollTop += mark.getBoundingClientRect().top - target.getBoundingClientRect().top - target.clientHeight / 2;
  }
}
