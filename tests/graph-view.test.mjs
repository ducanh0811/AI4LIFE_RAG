import test from 'node:test';
import assert from 'node:assert/strict';
import {graphWindow, readGraph} from '../frontend/assets/graph.mjs';

const graph = {
  document:{properties:{graph_node_id:'document'}},
  chunks:[2,0,1].map(ordinal => ({properties:{chunk_id:`c${ordinal}`,ordinal}})),
  relationships:[
    {type:'CONTAINS',source:'document',target:'c0',properties:{}},
    {type:'NEXT',source:'c0',target:'c1',properties:{}},
    {type:'NEXT',source:'c1',target:'c2',properties:{}},
  ],
};

test('graph window preserves source order and shows only stored edges inside window', () => {
  const result = graphWindow(graph, {offset:0, limit:2, type:'NEXT'});
  assert.deepEqual(result.chunks.map(node => node.properties.chunk_id), ['c0','c1']);
  assert.deepEqual(result.edges.map(edge => [edge.source,edge.target]), [['c0','c1']]);
  assert.equal(result.total,3);
});

test('ownership filter does not fabricate relationships for other chunks', () => {
  const result = graphWindow(graph, {type:'CONTAINS'});
  assert.deepEqual(result.edges.map(edge => edge.target), ['c0']);
});

test('chunk search and empty graph stay bounded', () => {
  assert.deepEqual(graphWindow(graph, {query:'c2'}).chunks.map(n => n.properties.chunk_id), ['c2']);
  assert.equal(graphWindow({chunks:[],relationships:[]}).edges.length,0);
});

test('automatic graph refresh follows the new current job', async () => {
  let current='job-a';
  const api=async path => path.endsWith('/current')
    ? {state:'ready',ingestion_job_id:current}
    : {ingestion_job_id:path.split('/').at(-2),chunks:[],relationships:[]};
  assert.equal((await readGraph(api)).id,'job-a');
  current='job-b';
  assert.equal((await readGraph(api)).id,'job-b');
  assert.equal((await readGraph(api,'explicit-job')).id,'explicit-job');
});
