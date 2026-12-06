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
