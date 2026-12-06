import test from 'node:test';
import assert from 'node:assert/strict';
import {graphWindow, readGraph} from '../frontend/assets/graph.mjs';
import * as graphView from '../frontend/assets/graph.mjs';

const graph = {
  document:{properties:{graph_node_id:'document'}},
  chunks:[2,0,1].map(ordinal => ({properties:{chunk_id:`c${ordinal}`,ordinal}})),
  relationships:[
    {type:'CONTAINS',source:'document',target:'c0',properties:{}},
    {type:'NEXT',source:'c0',target:'c1',properties:{}},
    {type:'NEXT',source:'c1',target:'c2',properties:{}},
  ],
};

test('network layout keeps all visible nodes finite, separated and inside the canvas', () => {
  assert.equal(typeof graphView.networkLayout, 'function');
  const nodes = [{id:'document',radius:42}, ...Array.from({length:40},(_,i)=>({id:`c${i}`,radius:32}))];
  const edges = nodes.slice(1).flatMap((node,i)=>[
    {source:'document',target:node.id,type:'CONTAINS'},
    ...(i ? [{source:`c${i-1}`,target:node.id,type:'NEXT'}] : []),
  ]);
  const positions = graphView.networkLayout(nodes,edges);
  assert.equal(positions.size,nodes.length);
  for (const node of nodes) {
    const p = positions.get(node.id);
    assert.ok(Number.isFinite(p.x) && Number.isFinite(p.y));
    assert.ok(p.x>=node.radius && p.x<=1100-node.radius);
    assert.ok(p.y>=node.radius && p.y<=780-node.radius);
    for (const other of nodes) {
      if (other===node) continue;
      const q = positions.get(other.id);
      assert.ok(Math.hypot(p.x-q.x,p.y-q.y)>=node.radius+other.radius-1);
    }
  }
});

test('arrows stop at circle borders and labels stay upright', () => {
  assert.equal(typeof graphView.edgeGeometry, 'function');
  const g=graphView.edgeGeometry({x:200,y:100,radius:32},{x:0,y:100,radius:42});
  assert.equal(g.start.x,168);
  assert.equal(g.end.x,46);
  assert.ok(g.angle>=-90 && g.angle<=90);
});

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
