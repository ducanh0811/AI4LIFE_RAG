import {chunkStats, highlightSource, renderChunkEnrichment} from './chunk-view.mjs';
import {escapeHTML as e, number as n} from './format.mjs';

export function initIngestion({api, post, notice}) {
  const $ = selector => document.querySelector(selector);
  let loadedJob = null, chunks = [], source = '', offset = null, loading = false;
  let activeChunk = null, selection = 0, pendingJob = null, loadedPhase = null;
  let catalogLoading = false, totalChunks = 0;

  async function preview() {
    const ticket = ++selection;
    const uri = $('#source-uri').value;
    if (!uri) return;
    $('#source-preview').textContent = 'Reading file...';
    try {
      const data = await api(`/v1/documents/source?source_uri=${encodeURIComponent(uri)}`, {signal:AbortSignal.timeout(15000)});
      if (ticket !== selection) return;
      $('#source-preview').textContent = data.text.length>3000 ? data.text.slice(0,3000)+'\n\n… Xem trước 3.000 ký tự đầu.' : data.text;
      $('#source-name').textContent = data.format === 'prepared-chunks-v1'
        ? `${data.name} · ${data.chunk_count} chunks đã chuẩn bị · giữ nguyên ranh giới khi index`
        : `${data.name} · Markdown gốc · dùng chunking hiện có`;
      $('#start-ingestion').textContent = data.format === 'prepared-chunks-v1' ? 'Embedding & index chunks' : 'Chia chunks & index Markdown';
      if(data.chunks_preview) $('#source-preview').textContent=data.chunks_preview.map((c,i)=>
        `Chunk ${i+1}: ${c.title}\nSummary: ${c.summary}\nKeywords: ${c.keywords.join(', ')}\n\n${c.text}`
      ).join('\n\n────────────────\n\n');
    } catch (error) {
      if (ticket === selection) {
        $('#source-preview').textContent = `Không thể xem file. ${error.message}`;
        notice(error.message);
      }
    }
  }

  async function sources() {
    if (catalogLoading) return;
    catalogLoading = true;
    const select = $('#source-uri'), refresh = $('#refresh-sources');
    const previous = select.value;
    refresh.disabled = true;
    $('#start-ingestion').disabled = true;
    $('#source-preview').textContent = 'Reading files...';
    try {
      const data = await api('/v1/documents/sources', {signal:AbortSignal.timeout(15000)});
      select.replaceChildren(...data.sources.map(item => {
        const option = document.createElement('option');
        option.value = item.source_uri;
        option.textContent = `${item.name} · ${n(item.size_bytes)} bytes`;
        return option;
      }));
      if (data.sources.some(item => item.source_uri === previous)) select.value = previous;
      $('#start-ingestion').disabled = data.sources.length === 0;
      if (data.sources.length) await preview();
      else $('#source-preview').textContent = 'Chưa có dữ liệu. Thêm file .md hoặc .chunks.json vào data/ rồi làm mới danh sách.';
    } catch (error) {
      select.replaceChildren();
      $('#source-name').textContent = 'File list unavailable';
      $('#source-preview').textContent = `Không thể tải danh sách file. ${error.message}\nBấm Refresh files để thử lại.`;
      notice(error.message);
    } finally {
      catalogLoading = false;
      refresh.disabled = false;
    }
  }

  function renderChunks() {
    const strategy = $('#strategy-filter').value;
    const type = $('#type-filter').value;
    const filtered = chunks.filter(c => (!strategy || c.metadata.chunking_strategy === strategy)
      && (!type || c.metadata.content_type === type));
    $('#chunk-list').replaceChildren(...filtered.map(chunk => {
      const button = document.createElement('button');
      button.className = 'chunk-card';
      button.type = 'button';
      button.dataset.chunk = chunk.chunk_id || chunk.point_id;
      button.setAttribute('aria-pressed', String(activeChunk === chunk));
      button.classList.toggle('active', activeChunk === chunk);
      button.innerHTML = `<span class="eyebrow">#${e(chunk.ordinal+1)} · ${e(chunk.metadata.content_type || 'prose')}${chunk.metadata.pages?.length?` · Trang ${e(chunk.metadata.pages.join(', '))}`:''}</span><b>${e(chunk.metadata.title || (chunk.heading_path || []).join(' › ') || 'Nội dung')}</b><span class="chunk-excerpt"></span>`;
      button.querySelector('.chunk-excerpt').textContent = chunk.text.slice(0,240);
      button.addEventListener('click', () => {
        choose(chunk);
        if (window.matchMedia('(max-width: 1100px)').matches) {
          $('.chunk-inspector').scrollIntoView({block:'start', behavior:'smooth'});
          $('.chunk-inspector').focus({preventScroll:true});
        }
      });
      return button;
    }));
    $('#chunk-count').textContent = `Đã tải ${n(chunks.length)} / ${n(totalChunks)} chunks`;
    $('#chunk-list-status').textContent = filtered.length
      ? `${n(filtered.length)} chunks trong danh sách${strategy || type ? ' · bộ lọc áp dụng trên chunks đã tải' : ''}`
      : 'Không có chunk khớp bộ lọc trong phần đã tải.';
    const stats = chunkStats(chunks);
    $('#chunk-stats').textContent = `Đã tải ${stats.count} chunks · Tokens min ${stats.min} / TB ${stats.mean.toFixed(1)} / max ${stats.max}`;
    if (!filtered.includes(activeChunk)) {
      if (filtered.length) choose(filtered[0]);
      else clearSelection();
    }
  }

  function clearSelection() {
    activeChunk = null;
    $('#chunk-title').textContent = 'Chọn chunk để xem chi tiết';
    $('#chunk-enrichment').innerHTML = '';
    $('#next-context').disabled = true;
    $('#showcase-source').textContent = source;
    for (const id of ['chunk-heading','chunk-source-text','chunk-indexed-text','synthetic-note','chunk-search-text','chunk-provenance','expanded-context']) $(`#${id}`).textContent = '';
  }

  function choose(chunk) {
    activeChunk = chunk;
    for (const button of $('#chunk-list').children) {
      const selected = button.dataset.chunk === (chunk.chunk_id || chunk.point_id);
      button.classList.toggle('active', selected);
      button.setAttribute('aria-pressed', String(selected));
    }
    $('#chunk-title').textContent = `Chunk ${chunk.ordinal+1} · ${chunk.metadata.title || 'Chi tiết'}`;
    $('#chunk-heading').textContent = (chunk.heading_path || []).join(' › ');
    const original = chunk.metadata.source_span_text ?? chunk.text;
    $('#chunk-source-text').textContent = original;
    $('#chunk-indexed-text').textContent = chunk.text;
    $('#synthetic-note').textContent = original !== chunk.text
      ? 'Nội dung có phần tái dựng (ví dụ header bảng lặp lại). Mở “Đoạn văn bản gốc” để đối chiếu.'
      : '';
    $('#chunk-search-text').textContent = chunk.metadata.search_text || '';
    $('#chunk-enrichment').innerHTML = renderChunkEnrichment(chunk);
    $('#chunk-provenance').textContent = JSON.stringify(chunk.metadata.provenance || {}, null, 2);
    $('#next-context').disabled = loadedPhase !== 'indexed';
    $('#expanded-context').textContent = '';
    highlightSource($('#showcase-source'), source, chunk);
  }

  async function page(id, cursor) {
    const query = cursor ? `&offset=${encodeURIComponent(cursor)}` : '';
    return api(`/v1/documents/ingestion-jobs/${encodeURIComponent(id)}/chunks?limit=100${query}`);
  }

  async function load(id, completed = false) {
    if (loadedJob === id && (loadedPhase === 'indexed' || !completed)) return;
    if (loading) { pendingJob = {id, completed}; return; }
    loading = true;
    $('#chunk-list-status').textContent = 'Đang tải chunks…';
    try {
      const snapshot = await api(`/v1/documents/ingestion-jobs/${encodeURIComponent(id)}/source`);
      $('#semantic-source-panel').hidden = !snapshot.preparation?.numbered_text;
      $('#semantic-numbered').textContent = snapshot.preparation?.numbered_text || '';
      if (snapshot.phase === 'source') {
        if (loadedJob !== id) { $('#showcase').hidden = true; clearSelection(); }
        return;
      }
      const result = await page(id);
      loadedPhase = snapshot.phase || 'indexed';
      loadedJob = id; chunks = result.chunks; source = snapshot.text; offset = result.next_offset;
      totalChunks = snapshot.chunk_count ?? chunks.length;
      clearSelection();
      $('#showcase').hidden = false;
      $('#showcase-source').textContent = source;
      $('#showcase-job').textContent = `${snapshot.source_uri || ''} · ${id} · ${snapshot.chunk_count || chunks.length} chunks · ${loadedPhase === 'indexed' ? 'INDEXED' : 'CHUNKED — embedding / indexing chưa hoàn tất'}`;
      $('#fallback-count').textContent = `Fallback: ${Object.entries(snapshot.fallback_counts || {}).map(([key,value]) => `${key}: ${value}`).join(', ') || '0'}`;
      $('#load-more-chunks').hidden = !offset;
      updateFilters(); renderChunks();
      if (loadedPhase !== 'indexed') {
        $('#next-chain').textContent = 'NEXT sẽ khả dụng sau khi embedding và cả hai kho index hoàn tất.';
        return;
      }
      try {
        const graph = await api(`/v1/documents/ingestion-jobs/${encodeURIComponent(id)}/graph`);
        const edges = graph.relationships.filter(edge => edge.type === 'NEXT');
        $('#next-chain').textContent = `${graph.chunks.length} chunk nodes · ${edges.length} NEXT edges\n` + edges.map(edge => `${edge.source.slice(0,8)} → ${edge.target.slice(0,8)}`).join('   ');
      } catch (error) { $('#next-chain').textContent = error.message; }
    } catch (error) { $('#chunk-list-status').textContent = `Không tải được chunks. ${error.message}`; notice(error.message); }
    finally {
      loading = false;
      const queued = pendingJob; pendingJob = null;
      if (queued) load(queued.id, queued.completed);
    }
  }

  function updateFilters() {
    for (const [id, key] of [['strategy-filter','chunking_strategy'],['type-filter','content_type']]) {
      const select = $(`#${id}`), previous = select.value;
      const values = [...new Set(chunks.map(c => c.metadata[key]).filter(Boolean))].sort();
      select.replaceChildren(...['',...values].map(value => {
        const option = document.createElement('option'); option.value=value; option.textContent=value || 'Tất cả'; return option;
      }));
      if (values.includes(previous)) select.value = previous;
    }
  }

  $('#load-more-chunks').addEventListener('click', async () => {
    if (loading || !offset) return;
    loading = true;
    $('#load-more-chunks').disabled = true;
    $('#load-more-chunks').textContent = 'Đang tải…';
    try {
      const result = await page(loadedJob, offset);
      chunks.push(...result.chunks); offset = result.next_offset;
      $('#load-more-chunks').hidden = !offset;
      updateFilters(); renderChunks();
    } catch (error) { notice(error.message); }
    finally {
      loading = false;
      $('#load-more-chunks').disabled = false;
      $('#load-more-chunks').textContent = 'Tải thêm 100 chunks';
      const queued = pendingJob; pendingJob = null;
      if (queued) load(queued.id, queued.completed);
    }
  });
  $('#next-context').addEventListener('click', async () => {
    if (!activeChunk) return;
    const selected = activeChunk;
    $('#next-context').disabled = true;
    try {
      const data = await api('/v1/retrieve/expand', post({chunk_id:selected.chunk_id, limit:Number($('#expand-limit').value)}));
      if (activeChunk !== selected) return;
      $('#expanded-context').textContent = data.neighbors.length
        ? data.neighbors.map(c => `#${c.ordinal+1}\n${c.source_text}`).join('\n\n')
        : 'Đây là chunk cuối, không có chunk NEXT.';
    } catch (error) { notice(error.message); }
    finally { $('#next-context').disabled = false; }
  });
  $('#retry-ingestion').addEventListener('click', async () => {
    const id = $('#job-id').value.trim();
    if (!id) return;
    try {
      await api(`/v1/documents/ingestion-jobs/${encodeURIComponent(id)}/retry`, post({}));
      document.dispatchEvent(new CustomEvent('ingestion:select-job', {detail:id}));
    } catch (error) { notice(error.message); }
  });
  $('#strategy-filter').addEventListener('change', renderChunks);
  $('#type-filter').addEventListener('change', renderChunks);
  $('#source-comparison').addEventListener('toggle', event => {
    if (event.target.open && activeChunk) highlightSource($('#showcase-source'), source, activeChunk);
  });
  $('#refresh-sources').addEventListener('click', sources);
  $('#source-uri').addEventListener('change', preview);
  sources();
  api('/v1/documents/current').then(current => {
    if (current.state === 'ready') document.dispatchEvent(new CustomEvent('ingestion:select-job', {detail:current.ingestion_job_id}));
    else { $('.ingestion-setup').open = true; notice('Index đang xử lý hoặc cần retry để khôi phục.'); }
  }).catch(() => { $('.ingestion-setup').open = true; });
  return {load};
}
