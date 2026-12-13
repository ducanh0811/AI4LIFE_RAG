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
  fire(type) { return this.listeners[type]?.({ preventDefault() {} }); }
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
const payloads = [];
vm.runInNewContext(script, {
  document: { querySelector: select, addEventListener() {}, createElement: () => new Element(), createTextNode: () => new Element() },
  window: { location: { port: '9012' } }, performance: { now: () => 100 },
  setInterval: () => 1, clearInterval() {},
  fetch(url, options) {
    if (url === '/api/health') return Promise.resolve({ ok: true, json: async () => ({ status: 'ready' }) });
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
})().catch(error => { console.error(error); process.exitCode = 1; });
