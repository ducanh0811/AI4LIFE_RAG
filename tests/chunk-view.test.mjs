import test from 'node:test';
import assert from 'node:assert/strict';
import {sourceSpan, chunkStats, renderChunkEnrichment} from '../frontend/assets/chunk-view.mjs';

test('enrichment inspector shows grounded section/chunk metadata and token counts safely',()=>{
  const html=renderChunkEnrichment({metadata:{sentence_ids:[2,3],source_token_count:20,search_token_count:35,
    enrichment:{title:'<title>',summary:'Tóm tắt.',keywords:['CAN','bus']},semantic_section:{title:'Section',summary:'Ngữ cảnh.'}}});
  assert.match(html,/&lt;title&gt;/);assert.match(html,/CAN/);assert.match(html,/20/);assert.match(html,/35/);assert.match(html,/Section/);assert.match(html,/2, 3/);
});

test('source offsets select Unicode codepoints rather than UTF16 units', () => {
  assert.deepEqual(sourceSpan('A😀B\r\n', 1, 2), {before:'A', selected:'😀', after:'B\r\n'});
});
test('stats aggregate actual chunk token counts and strategies', () => {
  assert.deepEqual(chunkStats([
    {token_count:4, metadata:{chunking_strategy:'prose'}},
    {token_count:8, metadata:{chunking_strategy:'table'}},
  ]), {count:2, min:4, mean:6, max:8, strategies:['prose','table']});
});
