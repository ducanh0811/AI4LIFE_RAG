import {escapeHTML as e, duration as ms, number as n, labels} from './format.mjs';
import {resolveApiBase} from './api.mjs';
const $ = selector => document.querySelector(selector);
const apiBase = resolveApiBase(window.location, $('meta[name="api-base"]')?.content);
let config = null, busy = false, noticeTimer;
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
  const text = $('#question').value.trim(), topK = Number($('#top-k').value), thinking = $('#thinking').checked;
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
    const payload = {message:text, top_k:topK, thinking, ...(options ? {options} : {})};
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
  finally {busy = false; $('#send').disabled = false; $('#clear-chat').disabled = false; $('#messages').scrollTop = $('#messages').scrollHeight; $('#question').focus();}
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
const thinkingBox = $('#thinking');
thinkingBox.checked = localStorage.getItem('thinking') === '1';
thinkingBox.addEventListener('change', () => localStorage.setItem('thinking', thinkingBox.checked ? '1' : '0'));
const initialWelcome = $('#messages').innerHTML;
$('#clear-chat').addEventListener('click', () => {if (!busy) {$('#messages').innerHTML = initialWelcome; $('#question').focus();}});
$('#messages').addEventListener('click', event => {const button = event.target.closest('[data-prompt]'); if (button) {$('#question').value = button.dataset.prompt; $('#question').focus();}});
async function loadConfig() {
  try {
    config = await api('/v1/monitoring/configuration');
    $('#model-info').innerHTML = `<b>Chat</b> ${e(config.llm_model || 'Chưa cấu hình')}<br><b>Embedding</b> ${e(config.embedding_model || 'Chưa cấu hình')}`;
  } catch (error) {$('#model-info').textContent = `Không đọc được cấu hình: ${error.message}`;}
}
loadConfig();
