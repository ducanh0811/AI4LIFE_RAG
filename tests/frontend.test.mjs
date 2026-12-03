import {test} from 'node:test';
import assert from 'node:assert/strict';
import {escapeHTML, duration, chartPoints} from '../frontend/assets/format.mjs';
import {resolveApiBase} from '../frontend/assets/api.mjs';
test('Live Server uses the backend origin while deployed UI stays same-origin', () => {
  assert.equal(resolveApiBase(new URL('http://localhost:5500/frontend/index.html')), 'http://localhost:8000');
  assert.equal(resolveApiBase(new URL('http://127.0.0.1:5501/')), 'http://127.0.0.1:8000');
  assert.equal(resolveApiBase(new URL('http://localhost:8000/')), '');
  assert.equal(resolveApiBase(new URL('https://rag.example.com/')), '');
  assert.equal(resolveApiBase(new URL('https://rag.example.com/'), 'https://api.example.com/'), 'https://api.example.com');
});
test('untrusted source metadata is escaped', () => {
  assert.equal(escapeHTML('<img src=x onerror="x">&'), '&lt;img src=x onerror=&quot;x&quot;&gt;&amp;');
});
test('missing duration is distinct from real zero', () => {
  assert.equal(duration(null), '—'); assert.equal(duration(0), '0.0 ms'); assert.equal(duration(1250), '1.25 s');
});
test('empty and single run charts avoid invalid coordinates', () => {
  assert.equal(chartPoints([]), ''); assert.equal(chartPoints([{total_ms:0}]), '240,130');
  assert.equal(chartPoints([{total_ms:10},{total_ms:20}]), '0,65 480,0');
});
