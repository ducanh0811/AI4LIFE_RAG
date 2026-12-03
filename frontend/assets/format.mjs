export function escapeHTML(value) {
  return String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
export function duration(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${value.toFixed(value < 10 ? 1 : 0)} ms`;
}
export function number(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString('vi-VN') : '—';
}
export function chartPoints(traces, width = 480, height = 130) {
  const values = traces.map(t => t.total_ms).filter(v => Number.isFinite(v) && v >= 0);
  const max = Math.max(1, ...values);
  return values.map((v, i) => `${values.length === 1 ? width / 2 : i * width / (values.length - 1)},${height - v / max * height}`).join(' ');
}
export const labels = {retrieval:'Retrieval · tổng', query_embedding:'Query embedding', search:'Hybrid search', rerank:'Rerank', reorder:'Document reorder', context:'Build context', llm:'Answer generation'};
