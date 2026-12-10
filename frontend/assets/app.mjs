import {initGraph} from './graph.mjs';
import {initIngestion} from './ingestion.mjs';
import {initBenchmark} from './benchmark.mjs';
import {escapeHTML as e, duration as ms, number as n, chartPoints, labels} from './format.mjs';
import {resolveApiBase} from './api.mjs';
const $ = selector => document.querySelector(selector);
const apiBase = resolveApiBase(window.location, $('meta[name="api-base"]')?.content);
$('#api-docs').href = `${apiBase}/docs`;
let showcase, graphView, benchmarkView;
let config = null, traces = [], busy = false, currentJob = null, queuedJob = null, jobPending = false, jobLoading = false, noticeTimer;
const headings = {chat:['Playground','Hỏi từ dữ liệu của bạn','Đặt câu hỏi và kiểm tra nguồn trích dẫn.'], ingestion:['Ingestion','Nhập dữ liệu','Chọn file, tạo embedding và kiểm tra chunks đã index.'], metrics:['Performance','Hiệu suất','Thời gian xử lý và token của các lượt chạy gần đây.']};
headings.graph = ['Neo4j Graph','Neo4j relationships','Document / Chunk - CONTAINS / NEXT'];
headings.benchmark = ['Benchmark','Đo chất lượng trên bộ câu hỏi','Chạy retrieval và QA, đối chiếu nguồn và xem kết quả từng câu.'];
function showView(view) {
  if (!headings[view]) return;
  $('#refresh').hidden=view!=='metrics';
  document.querySelectorAll('.view').forEach(el => {el.hidden = el.id !== `view-${view}`;});
  document.querySelectorAll('[data-view]').forEach(el => {
    el.classList.toggle('active', el.dataset.view === view);
    if (el.dataset.view === view) el.setAttribute('aria-current','page'); else el.removeAttribute('aria-current');
  });
  $('#breadcrumb').textContent = headings[view][0];
  $('#page-title').textContent = `${headings[view][1]}.`;
  $('#page-subtitle').textContent = headings[view][2];
  if (view === 'metrics') refreshMetrics();
  if (view === 'graph') graphView?.refresh();
  if (view === 'benchmark') benchmarkView?.refresh();
}
function notice(text) {clearTimeout(noticeTimer); $('#notice').textContent = text; $('#notice').hidden = false; noticeTimer = setTimeout(() => {$('#notice').hidden = true;}, 6500);}
async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(`${apiBase}${path}`, {...options, headers: {'Content-Type':'application/json', ...options.headers}});
  } catch {
    throw new Error(`Không kết nối được API tại ${apiBase || window.location.origin}. Kiểm tra backend đang chạy.`);
  }
  let data;
  try {data = await response.json();} catch {throw new Error(`Server trả dữ liệu không hợp lệ (${response.status}).`);}
  if (!response.ok) {
    const detail = typeof data.detail === 'string' ? data.detail : data.error?.message || `Yêu cầu không hợp lệ (HTTP ${response.status})`;
    const error = new Error(`${detail}${response.status === 404 ? ' · ID không tồn tại hoặc đã hết thời gian lưu.' : ''}`);
    error.status = response.status; error.data = data; throw error;
  }
  return data;
}
const post = body => ({method:'POST', body:JSON.stringify(body)});
function badge(status) {return `<span class="badge ${status === 'error' || status === 'failed' ? 'error' : status === 'ok' || status === 'completed' ? '' : 'pending'}">${e(status)}</span>`;}
function empty(text) {return `<div class="empty">${e(text)}</div>`;}
function renderRun(trace, target) {
  const counts = trace.counts || {}, usage = trace.usage;
  const total = Math.max(trace.total_ms, 1);
  target.innerHTML = `${badge(trace.status)}<div class="run-summary"><div>BACKEND LATENCY<strong>${ms(trace.total_ms)}</strong></div><div>TOTAL TOKENS<strong>${n(usage?.total_tokens)}</strong></div></div><p class="trace-id">TRACE ${e(trace.trace_id)}</p>
    ${trace.steps.map(step => {
      const left = Math.min(100, Math.max(0, step.offset_ms / total * 100));
      const width = Math.max(0, Math.min(100 - left, (step.duration_ms || 0) / total * 100));
      const child = ['query_embedding','search'].includes(step.name);
      return `<div class="step ${child ? 'child' : step.name === 'retrieval' ? 'parent' : ''}"><div class="step-title"><span class="${step.status === 'error' ? 'error' : ''}">${e(labels[step.name] || step.name)}</span><span>${ms(step.duration_ms)}</span></div><div class="track"><div class="bar" style="left:${left}%;width:${width}%"></div></div></div>`;
    }).join('')}
    <div class="counts"><div>Chunks đưa vào context<b>${n(counts.returned_chunks)}</b></div><div>Context characters<b>${n(counts.context_chars)}</b></div><div>Input tokens<b>${n(usage?.prompt_tokens)}</b></div><div>Output tokens<b>${n(usage?.completion_tokens)}</b></div></div>
    ${trace.error_type ? `<div class="run-flags error">Lỗi: ${e(trace.error_type)}</div>` : ''}
    ${!usage ? '<p class="muted fine">Provider chưa trả token usage. Không ước tính token hay chi phí.</p>' : ''}`;
}
function message(role, text) {
  $('#welcome')?.remove();
  const el = document.createElement('div'); el.className = `message ${role}`;
  el.innerHTML = `<div class="message-label"><span class="avatar">${role === 'user' ? '↗' : '✳'}</span>${role === 'user' ? 'BẠN' : 'AI4LIFE'}</div><div class="message-text"></div>`;
  el.querySelector('.message-text').textContent = text;
  $('#messages').append(el); $('#messages').scrollTop = $('#messages').scrollHeight;
  return el;
}
const optKeys = ['A', 'B', 'C', 'D'];
const optInputs = optKeys.map(k => $(`#opt-${k}`));
const composerFields = [$('#question'), ...optInputs];
function collectOptions() {
  const opts = {};
  for (let i = 0; i < optKeys.length; i += 1) {
    const val = optInputs[i].value.trim();
    if (val) opts[optKeys[i]] = val;
  }
  return Object.keys(opts).length >= 2 ? opts : null;
}
function clearComposer() {
  $('#question').value = '';
  for (const input of optInputs) input.value = '';
}
$('#chat-form').addEventListener('submit', async event => {
  event.preventDefault(); if (busy) return;
  const text = $('#question').value.trim(), topK = Number($('#top-k').value);
  if (!text) {$('#question').focus(); return;}
  if (!Number.isInteger(topK) || topK < 1 || topK > 50) {notice('Top K phải là số nguyên từ 1 đến 50.'); $('#top-k').focus(); return;}
  const options = collectOptions();
  busy = true; $('#send').disabled = true; $('#clear-chat').disabled = true;
  const userDisplay = options
    ? `${text}\n${Object.entries(options).map(([k, v]) => `${k}. ${v}`).join('\n')}`
    : text;
  message('user', userDisplay); clearComposer();
  const answer = message('assistant', 'Đang truy xuất nguồn và tạo câu trả lời…');
  const start = performance.now();
  try {
    const payload = options ? {message:text, top_k:topK, options} : {message:text, top_k:topK};
    const result = await api('/v1/chat', post(payload));
    const textEl = answer.querySelector('.message-text');
    textEl.textContent = result.answer;
    if (result.selected_option) {
      const pill = document.createElement('span');
      pill.className = 'mcq-badge';
      pill.textContent = `Đáp án: ${result.selected_option}`;
      textEl.before(pill);
    }
    if (result.fallback_reason === 'retrieval_unavailable') {
      const fallback = document.createElement('p');
      fallback.className = 'muted fine';
      fallback.textContent = 'Không thể truy cập knowledge base · Vui lòng thử lại sau.';
      answer.append(fallback);
    }
    const sources = document.createElement('div'); sources.className = 'sources';
    for (const citation of result.citations || []) {
      const chip = document.createElement('span'); chip.className = 'source';
      chip.textContent = `[${citation.index}] ${citation.chunk_id}`;
      chip.title = citation.source_uri || citation.chunk_id; sources.append(chip);
    }
    answer.append(sources);
    const run = document.createElement('button'); run.className = 'text-button run-button';
    run.textContent = `${ms(result.performance.total_ms)} backend · ${ms(performance.now() - start)} client · Xem run ↗`;
    run.addEventListener('click', () => {renderRun(result.performance, $('#run-detail'));}); answer.append(run);
    renderRun(result.performance, $('#run-detail'));
  } catch (error) {answer.querySelector('.message-text').textContent = `Không thể hoàn tất câu trả lời. ${error.message}`; answer.classList.add('error');}
  finally {busy = false; $('#send').disabled = false; $('#clear-chat').disabled = false; $('#messages').scrollTop = $('#messages').scrollHeight; $('#question').focus(); refreshMetrics();}
});
const navGrid = {
  0: {down: 1},
  1: {up: 0, down: 3, right: 2},
  2: {up: 0, down: 4, left: 1},
  3: {up: 1, right: 4},
  4: {up: 2, left: 3},
};
composerFields.forEach((field, idx) => {
  field.addEventListener('keydown', event => {
    if (event.isComposing) return;
    if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(event.key) && !event.shiftKey && !event.ctrlKey && !event.altKey && !event.metaKey) {
      if (field.selectionStart !== field.selectionEnd) return;
      const pos = field.selectionStart, val = field.value;
      const atStart = pos === 0, atEnd = pos === val.length;
      const onFirstLine = !val.slice(0, pos).includes('\n');
      const onLastLine = !val.slice(pos).includes('\n');
      let targetIdx = null;
      if (event.key === 'ArrowUp' && onFirstLine) targetIdx = navGrid[idx]?.up ?? null;
      else if (event.key === 'ArrowDown' && onLastLine) targetIdx = navGrid[idx]?.down ?? null;
      else if (event.key === 'ArrowLeft' && atStart) targetIdx = navGrid[idx]?.left ?? null;
      else if (event.key === 'ArrowRight' && atEnd) targetIdx = navGrid[idx]?.right ?? null;
      if (targetIdx !== null) {
        event.preventDefault();
        const next = composerFields[targetIdx];
        next.focus();
        const caret = event.key === 'ArrowRight' ? 0 : next.value.length;
        next.setSelectionRange(caret, caret);
      }
      return;
    }
    if (event.key !== 'Enter') return;
    if (event.ctrlKey || event.metaKey) {
      event.preventDefault();
      $('#chat-form').requestSubmit();
      return;
    }
    if (event.shiftKey) return;
    event.preventDefault();
    if (idx === 0) {
      if (!$('#question').value.trim()) return;
      optInputs[0].focus();
      return;
    }
    if (idx === 1 && !optInputs.some(el => el.value.trim())) {
      $('#chat-form').requestSubmit();
      return;
    }
    if (idx < composerFields.length - 1) {
      composerFields[idx + 1].focus();
    } else {
      $('#chat-form').requestSubmit();
    }
  });
});
optInputs[0].addEventListener('paste', event => {
  const pasted = (event.clipboardData || window.clipboardData)?.getData('text') || '';
  const lines = pasted.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  if (lines.length < 2 || lines.length > 4) return;
  if (optInputs.slice(1).some(el => el.value.trim())) return;
  event.preventDefault();
  lines.forEach((line, i) => {
    optInputs[i].value = line.replace(/^(?:[-*•]\s*)?(?:\(?[A-Da-d1-4]\)?[\.\)\:]|\([A-Da-d1-4]\))\s+/, '').trim();
  });
  optInputs[Math.min(lines.length - 1, optInputs.length - 1)].focus();
});
const initialWelcome = $('#messages').innerHTML;
$('#clear-chat').addEventListener('click', () => {if (!busy) {$('#messages').innerHTML = initialWelcome; $('#question').focus();}});
$('#messages').addEventListener('click', event => {const button = event.target.closest('[data-prompt]'); if (button) {$('#question').value = button.dataset.prompt; $('#question').focus();}});
document.querySelectorAll('[data-view]').forEach(button => button.addEventListener('click', () => showView(button.dataset.view)));

async function loadConfig() {
  try {
    config = await api('/v1/monitoring/configuration');
    $('#model-info').innerHTML = `<b>Chat</b> ${e(config.llm_model || 'Chưa cấu hình')}<br><b>Embedding</b> ${e(config.embedding_model || 'Chưa cấu hình')}`;
  } catch (error) {$('#model-info').textContent = `Không đọc được cấu hình: ${error.message}`;}
}
let metricsLoading = false;
async function refreshMetrics() {
  if (metricsLoading) return;
  metricsLoading = true;
  try {
    const kind = $('#kind-filter').value;
    const data = await api(`/v1/monitoring/metrics${kind ? `?kind=${encodeURIComponent(kind)}` : ''}`);
    traces = data.traces;
    $('#metrics-scope').textContent = `Tối đa ${data.capacity} lượt gần nhất trong một API process, từ ${new Date(data.process_started_at).toLocaleString('vi-VN')}. Reset khi restart. p50/p95 gồm cả lượt lỗi.`;
    const stats = [['Workflow runs',n(data.sample_count),`${n(data.successful)} thành công · ${n(data.failed)} lỗi`],['Success rate',data.success_rate_pct === null ? '—' : `${data.success_rate_pct}%`,'Trong các lượt đã kết thúc'],['Median latency · p50',ms(data.p50_ms),'Thời gian backend toàn lượt'],['Tail latency · p95',ms(data.p95_ms),`${n(data.active)} lượt đang chạy · mọi loại`]];
    $('#stats').innerHTML = stats.map(([label,value,note]) => `<div class="stat"><span>${e(label)}</span><strong>${e(value)}</strong><small>${e(note)}</small></div>`).join('');
    const chart = [...traces].reverse();
    const max = Math.max(1, ...chart.map(t => t.total_ms));
    $('#latency-chart').innerHTML = chart.length ? `<svg viewBox="-45 -15 540 175" role="img" aria-label="Latency từng lượt, từ cũ đến mới. Chi tiết trong bảng Recent runs."><text x="-42" y="4">${e(ms(max))}</text><text x="-42" y="130">0</text><path d="M0 0H480M0 65H480M0 130H480" stroke="#edf0e6" fill="none"/><polyline points="${chartPoints(chart)}"/>${chart.map((t,i) => `<circle cx="${chart.length === 1 ? 240 : i * 480 / (chart.length - 1)}" cy="${130 - t.total_ms / max * 130}" r="3" fill="${t.status === 'ok' ? '#71994d' : '#bd6c5c'}"><title>${e(t.trace_id)} · ${e(ms(t.total_ms))}</title></circle>`).join('')}<text x="0" y="153">Cũ nhất</text><text x="435" y="153">Mới nhất</text></svg>` : empty('Chưa có lượt chạy. Gửi câu hỏi để bắt đầu đo.');
    const maxStage = Math.max(1, ...data.stages.map(s => s.mean_ms));
    $('#stage-chart').innerHTML = data.stages.length ? data.stages.map(s => `<div class="step"><div class="step-title"><span>${e(labels[s.name] || s.name)} (${s.samples})</span><span>${ms(s.mean_ms)}</span></div><div class="track"><div class="bar" style="width:${s.mean_ms / maxStage * 100}%"></div></div></div>`).join('') + '<p class="muted fine">Trung bình các bước thành công. Bước cha và bước con có thời gian chồng lấp.</p>' : empty('Chưa có timing từng bước.');
    $('#run-count').textContent = `${traces.length} RUNS`;
    $('#runs').innerHTML = traces.length ? traces.map((t,i) => `<tr><td><button class="trace-link" data-run="${i}">${e(t.trace_id.slice(0,12))} ↗</button></td><td>${e(t.kind)}</td><td>${e(new Date(t.started_at).toLocaleTimeString('vi-VN'))}</td><td>${badge(t.status)}</td><td>${ms(t.total_ms)}</td><td>${n(t.usage?.total_tokens)}</td></tr>`).join('') : '<tr><td colspan="6">Chưa có dữ liệu workflow.</td></tr>';
    $('#metrics-detail').hidden = true;
  } catch (error) {notice(`Metrics chưa khả dụng: ${error.message}`);}
  finally {metricsLoading = false;}
}
$('#runs').addEventListener('click', event => {const button = event.target.closest('[data-run]'); if (button) {const target = $('#metrics-detail'); target.hidden = false; renderRun(traces[Number(button.dataset.run)], target); target.scrollIntoView({block:'nearest'});}});
$('#kind-filter').addEventListener('change', refreshMetrics);
$('#refresh').addEventListener('click', refreshMetrics);
async function currentDocument() {
  try {
    const current=await api('/v1/documents/current');
    $('#current-document').innerHTML=current.source_uri
      ? `<strong>${e(current.source_uri.replace('local://',''))}</strong><span>${n(current.chunk_count)} chunks · ${current.state==='ready'?'Sẵn sàng':'Đang xử lý'} · ${current.enrichment_enabled?'Có summary & keywords':'Nội dung gốc'}</span>`
      : '<span>Chưa có tài liệu được index. Chọn file trong tab Ingestion.</span>';
  } catch(error) {$('#current-document').textContent=error.status===404?'Chưa có tài liệu được index. Chọn file trong tab Ingestion.':'Không đọc được trạng thái tài liệu.';}
}
async function health() {
  $('#refresh-health').disabled = true;
  try {const data = await api('/v1/monitoring/health'); $('#health').innerHTML = data.services.map(s => `<span class="health-item ${s.status === 'ok' ? '' : s.status === 'not_checked' ? 'unknown' : 'off'}" title="${e(s.status)}">${e(s.name)} · ${s.status === 'ok' ? 'OK' : s.status === 'not_checked' ? 'chưa kiểm tra' : 'mất kết nối'}</span>`).join('');}
  catch {$('#health').textContent = 'Không kết nối được API';}
  finally {$('#refresh-health').disabled = false;}
}
$('#refresh-health').addEventListener('click', health);
async function loadJob(id) {
  if (jobLoading) {queuedJob = id; return;}
  jobLoading = true; currentJob = id;
  try {
    const job = await api(`/v1/documents/ingestion-jobs/${encodeURIComponent(id)}`);
    jobPending = ['pending','processing'].includes(job.state);
    if(!jobPending)currentDocument();
    $('#retry-ingestion').hidden = !(job.state === 'failed' && job.retryable);
    if (job.state === 'completed' || job.steps?.some(step => step.name === 'search_enrichment' && step.status === 'completed')) {
      showcase?.load(id, job.state === 'completed');
    }
    const fields = [['Chunks',job.chunk_count],['Qdrant points',job.qdrant_point_count],['Graph nodes',job.graph_node_count],['Graph relationships',job.graph_relationship_count]];
    $('#job-detail').className = '';
    const active=job.steps?.find(step=>step.status==='running');
    $('#job-detail').innerHTML = `<div class="divider"></div>${badge(job.state)}<p>${e(job.source_uri.replace('local://',''))}</p><p><b>${n(job.chunk_count)} chunks</b>${active?` · ${e(active.name)}`:''}</p>${job.last_error ? `<p class="error muted">${e(job.failure_stage)}: ${e(job.last_error)}</p>` : ''}<details><summary>Timeline và thông tin kỹ thuật</summary><p class="trace-id">${e(id)}</p><p>Lần xử lý: ${n(job.attempt_count)}</p><div class="counts">${fields.map(([label,value]) => `<div>${label}<b>${n(value)}</b></div>`).join('')}</div>${(job.steps || []).map(step => `<div class="step"><div class="step-title"><span>${e(step.name)} · ${e(step.status)}</span><span>${ms(step.duration_ms)}</span></div></div>`).join('')}</details>`;
  } catch (error) {jobPending = false; $('#job-detail').className = 'empty small error'; $('#job-detail').textContent = error.message;}
  finally {
    jobLoading = false;
    const nextJob = queuedJob; queuedJob = null;
    if (nextJob && nextJob !== id) loadJob(nextJob);
  }
}
$('#job-form').addEventListener('submit', event => {event.preventDefault(); const id = $('#job-id').value.trim(); if (id) loadJob(id);});
setInterval(() => {if (currentJob && jobPending && $('#job-auto').checked && !document.hidden) loadJob(currentJob);}, 5000);
$('#ingest-form').addEventListener('submit', async event => {
  event.preventDefault(); const button = event.submitter; button.disabled = true;
  try {
    const data = await api('/v1/documents/ingestion-jobs', post({source_uri:$('#source-uri').value.trim()}));
    const id = data.ingestion_job_id;
    $('#ingest-result').textContent = id ? `Đã tạo job: ${id}` : 'Đã gửi yêu cầu. Kiểm tra response qua API docs để lấy job ID.';
    if (id) {$('#job-id').value = id; loadJob(id);}
  } catch (error) {$('#ingest-result').textContent = error.message;}
  finally {button.disabled = false;}
});
showcase = initIngestion({api, post, notice});
graphView = initGraph({api});
benchmarkView = initBenchmark({api,notice,root:$('#view-benchmark'),apiBase});
window.addEventListener('pagehide',()=>benchmarkView.destroy());
document.addEventListener('ingestion:select-job', event => {$('#job-id').value = event.detail; loadJob(event.detail);});
loadConfig(); currentDocument(); refreshMetrics(); health();
