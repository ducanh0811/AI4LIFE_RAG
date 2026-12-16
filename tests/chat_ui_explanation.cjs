const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync(process.argv[2], 'utf8');
assert.match(html, /<button\b[^>]*id="explain-toggle"[^>]*type="button"[^>]*aria-pressed="false"/);
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

class Element {
  constructor() {
    this.value = ''; this.checked = false; this.hidden = false; this.style = {};
    this.children = []; this.listeners = {}; this.attrs = {}; this.className = '';
    this.classList = { add() {}, remove() {} };
  }
  addEventListener(type, listener) { this.listeners[type] = listener; }
  fire(type, event = {}) { return this.listeners[type]?.({ preventDefault() {}, ...event }); }
  requestSubmit() { return this.fire('submit'); }
  click() { return this.fire('click'); }
  focus() {}
  remove() {}
  removeAttribute(name) { delete this.attrs[name]; }
  getAttribute(name) { return this.attrs[name] ?? null; }
  setAttribute(name, value) { this.attrs[name] = String(value); }
  append(...elements) { elements.forEach(el => { el.parent = this; this.children.push(el); }); }
  before(el) { el.parent = this.parent; this.parent.children.splice(this.parent.children.indexOf(this), 0, el); }
  querySelector(selector) {
    for (const child of this.children) {
      if (child.className.split(' ').includes(selector.slice(1))) return child;
      const found = child.querySelector(selector);
      if (found) return found;
    }
    return null;
  }
  set innerHTML(value) {
    this.markup = value;
    if (value.includes('class="bot-body"')) {
      const body = new Element(); body.className = 'bot-body';
      const answer = new Element(); answer.className = 'bot-answer loading';
      body.append(answer); this.append(body);
    }
  }
  get innerHTML() { return this.markup || ''; }
}

const elements = new Map();
const select = selector => {
  if (!elements.has(selector)) elements.set(selector, new Element());
  return elements.get(selector);
};
select('#explain-toggle').setAttribute('aria-pressed', 'false');
let pendingFetch;
const documentEvents = new Map();
const payloads = [];
vm.runInNewContext(script, {
  document: { querySelector: select, addEventListener: (type, handler) => documentEvents.set(type, handler),
    createElement: () => new Element(), createTextNode: () => new Element() },
  FileReader: class {
    readAsDataURL() { this.result = 'data:image/png;base64,AAAA'; this.onload(); }
  },
  window: { location: { port: '9012' } }, performance: { now: () => 100 },
  setInterval: () => 1, clearInterval() {},
  fetch(url, options) {
    if (url === '/api/health') return Promise.resolve({ ok: true, json: async () => ({ status: 'ready' }) });
    if (url === '/api/ocr') return Promise.resolve({ ok: true, json: async () => ({
      question: 'Which system?', options: { A: 'Alpha', B: 'Beta', C: 'Gamma', D: 'Delta' }, answer_mode: 'single',
    }) });
    assert.equal(url, '/api/chat');
    payloads.push(JSON.parse(options.body));
    return new Promise(resolve => { pendingFetch = resolve; });
  },
}, { filename: 'chat_ui/index.html' });

async function submit(explain, flipDuringRequest, selection) {
  const toggle = select('#explain-toggle');
  if ((toggle.getAttribute('aria-pressed') === 'true') !== explain) toggle.click();
  assert.equal(toggle.getAttribute('aria-pressed'), String(explain));
  select('#question').value = 'Which system?';
  select('#opt-A').value = 'Alpha'; select('#opt-B').value = 'Beta';
  const pending = select('#chat-form').fire('submit');
  assert.equal(payloads.at(-1).explain, explain);
  if (flipDuringRequest) toggle.click();
  pendingFetch({ ok: true, json: async () => ({ answer: 'Grounded explanation.', ...selection }) });
  await pending;
  const bot = select('#messages').children.filter(el => el.className === 'msg-bot').at(-1);
  const answer = bot.querySelector('.bot-answer');
  const badge = bot.querySelector('.mcq-badge');
  assert.equal(answer.textContent, 'Grounded explanation.');
  assert.equal(answer.hidden, Boolean(badge) && !explain);
  assert.equal(bot.querySelector('.meta-row').innerHTML.includes('Giải thích'), explain);
  if (selection.selected_option) assert.equal(badge.textContent, 'Đáp án: A');
  if (selection.selected_options) assert.equal(badge.textContent, 'Đáp án: A, B');
}

(async () => {
  await submit(false, false, { selected_option: 'A' });
  await submit(true, true, { selected_option: 'A' });
  await submit(false, true, { selected_option: 'A' });
  await submit(true, true, { selected_options: ['A', 'B'] });
  await submit(false, false, {});
  assert.equal(payloads.length, 5);

  await documentEvents.get('paste')({
    preventDefault() {}, clipboardData: { files: [{ type: 'image/png', size: 4 }] },
  });
  const question = select('#question');
  assert.equal(payloads.length, 5);
  question.fire('keydown', { key: 'Enter', shiftKey: true });
  assert.equal(payloads.length, 5);
  select('#opt-D').value = '';
  question.fire('keydown', { key: 'Enter' });
  assert.equal(payloads.length, 5);
  select('#opt-D').value = 'Edited Delta';
  // Enter inside opt-A moves to opt-B instead of prematurely submitting the OCR draft
  select('#opt-A').fire('keydown', { key: 'Enter' });
  assert.equal(payloads.length, 5);
  // Enter on question box submits when all A-D are present
  question.fire('keydown', { key: 'Enter' });
  assert.equal(payloads.length, 6);
  assert.deepEqual(payloads.at(-1).options, { A: 'Alpha', B: 'Beta', C: 'Gamma', D: 'Edited Delta' });
  pendingFetch({ ok: true, json: async () => ({ answer: 'A', selected_option: 'A' }) });
  await new Promise(resolve => setImmediate(resolve));

  // Clearing all inputs via keyboard resets hasOcrDraft
  await documentEvents.get('paste')({
    preventDefault() {}, clipboardData: { files: [{ type: 'image/png', size: 4 }] },
  });
  for (const sel of ['#question', '#opt-A', '#opt-B', '#opt-C', '#opt-D']) {
    select(sel).value = '';
    select(sel).fire('input');
  }
  select('#question').value = 'Fresh manual question';
  select('#opt-A').value = '1'; select('#opt-B').value = '2'; select('#opt-C').value = '3'; select('#opt-D').value = '4';
  question.fire('keydown', { key: 'Enter' });
  assert.equal(payloads.length, 6);

  // Multiple-choice toggle without options preserves question draft and blocks submit
  select('#multiple-toggle').checked = true;
  select('#question').value = 'Keep my draft';
  select('#opt-A').value = ''; select('#opt-B').value = ''; select('#opt-C').value = ''; select('#opt-D').value = '';
  select('#chat-form').fire('submit');
  assert.equal(payloads.length, 6);
  assert.equal(select('#question').value, 'Keep my draft');

  // Open-ended question (no options) automatically sends explain=true for a full text answer
  select('#multiple-toggle').checked = false;
  select('#explain-toggle').setAttribute('aria-pressed', 'false');
  const openPending = select('#chat-form').fire('submit');
  assert.equal(payloads.length, 7);
  assert.equal(payloads.at(-1).explain, true);
  assert.equal(payloads.at(-1).options, undefined);
  pendingFetch({ ok: true, json: async () => ({ answer: 'Manchester là phương pháp điều chế pha xung.' }) });
  await openPending;

  // Dropping an image file behaves like pasting it: OCR fills the draft
  let prevented = 0;
  const dataTransfer = { types: ['Files'], files: [{ type: 'image/png', size: 4 }] };
  documentEvents.get('dragover')({ preventDefault() { prevented += 1; }, dataTransfer });
  await documentEvents.get('drop')({ preventDefault() { prevented += 1; }, dataTransfer });
  assert.equal(prevented, 2);
  assert.equal(select('#question').value, 'Which system?');
  // Dragging plain text keeps the browser default
  documentEvents.get('drop')({ preventDefault() { prevented += 1; }, dataTransfer: { types: ['text/plain'] } });
  assert.equal(prevented, 2);

  // Dán khối "Câu hỏi: ... Đáp án: A. ..." vào ô câu hỏi -> tách câu hỏi và A-D, Enter gửi được
  const clearAll = () => {
    for (const sel of ['#question', '#opt-A', '#opt-B', '#opt-C', '#opt-D']) { select(sel).value = ''; select(sel).fire('input'); }
  };
  const pasteText = (text) => {
    let blocked = false;
    select('#question').fire('paste', { preventDefault() { blocked = true; }, clipboardData: { getData: () => text } });
    return blocked;
  };
  clearAll();
  const block = [
    'Câu hỏi: Trong mô hình phân cấp chức năng của một công ty sản xuất công nghiệp, thứ tự các cấp mạng đi từ dưới lên trên là gì?',
    'Đáp án:',
    'A. Bus trường → Bus hệ thống → Mạng xí nghiệp → Mạng công ty',
    'B. Mạng công ty → Mạng xí nghiệp → Bus hệ thống → Bus trường',
    'C. Bus hệ thống → Bus trường → Mạng công ty → Mạng xí nghiệp',
    'D. Mạng xí nghiệp → Bus trường → Mạng công ty → Bus hệ thống',
  ].join('\r\n');
  assert.equal(pasteText(block), true);
  assert.equal(select('#question').value, 'Trong mô hình phân cấp chức năng của một công ty sản xuất công nghiệp, thứ tự các cấp mạng đi từ dưới lên trên là gì?');
  assert.equal(select('#opt-A').value, 'Bus trường → Bus hệ thống → Mạng xí nghiệp → Mạng công ty');
  assert.equal(select('#opt-D').value, 'Mạng xí nghiệp → Bus trường → Mạng công ty → Bus hệ thống');
  const before = payloads.length;
  select('#question').fire('keydown', { key: 'Enter' });
  assert.equal(payloads.length, before + 1);
  assert.equal(payloads.at(-1).options.B, 'Mạng công ty → Mạng xí nghiệp → Bus hệ thống → Bus trường');
  assert.match(payloads.at(-1).message, /^Trong mô hình phân cấp/);
  pendingFetch({ ok: true, json: async () => ({ answer: 'A', selected_option: 'A' }) });
  await new Promise(resolve => setImmediate(resolve));

  // Biến thể: nhãn thường, "Đáp án:" cùng dòng với A, phương án xuống dòng, ba phương án
  clearAll();
  assert.equal(pasteText('câu hỏi: Hai ý?\nĐÁP ÁN: a) Một\nvà tiếp\nB) Hai\n(c) Ba'), true);
  assert.equal(select('#question').value, 'Hai ý?');
  assert.equal(select('#opt-A').value, 'Một và tiếp');
  assert.equal(select('#opt-C').value, 'Ba');
  assert.equal(select('#opt-D').value, '');
  // Không có nhãn "Câu hỏi:" và "Đáp án:", chỉ câu hỏi rồi A. B.
  clearAll();
  assert.equal(pasteText('Mạng nào nhanh hơn?\nA. Ethernet\nB. RS-485'), true);
  assert.equal(select('#question').value, 'Mạng nào nhanh hơn?');
  assert.equal(select('#opt-B').value, 'RS-485');

  // Văn bản thường, chỉ một phương án, hoặc ô phương án đã có chữ: giữ nguyên hành vi dán mặc định
  clearAll();
  assert.equal(pasteText('PROFIBUS DP-V2 là gì?'), false);
  assert.equal(pasteText('Câu hỏi: Chỉ một ý?\nĐáp án:\nA. Duy nhất'), false);
  select('#opt-B').value = 'đã có';
  assert.equal(pasteText(block), false);
  assert.equal(select('#question').value, '');
})().catch(error => { console.error(error); process.exitCode = 1; });
