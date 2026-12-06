import test from 'node:test';
import assert from 'node:assert/strict';
import {sourceSpan, chunkStats} from '../frontend/assets/chunk-view.mjs';

test('source offsets select Unicode codepoints rather than UTF16 units', () => {
  assert.deepEqual(sourceSpan('A😀B\r\n', 1, 2), {before:'A', selected:'😀', after:'B\r\n'});
});
test('stats aggregate actual chunk token counts and strategies', () => {
  assert.deepEqual(chunkStats([
    {token_count:4, metadata:{chunking_strategy:'prose'}},
    {token_count:8, metadata:{chunking_strategy:'table'}},
  ]), {count:2, min:4, mean:6, max:8, strategies:['prose','table']});
});
