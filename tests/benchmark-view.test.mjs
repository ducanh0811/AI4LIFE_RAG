import test from 'node:test';
import assert from 'node:assert/strict';
import {renderBenchmarkSummary,renderCaseRows,renderCaseDetail,compareRuns,parseDataset,buildRunConfig} from '../frontend/assets/benchmark-view.mjs';
import {BenchmarkSession} from '../frontend/assets/benchmark.mjs';

test('summary reports selected denominator and distinguishes null from zero',()=>{
  const html=renderBenchmarkSummary({metrics:{correctness:{mean:null,scored:0},mrr_at_k:{mean:0,scored:2}}}, {done:2,total:200,failed:1});
  assert.match(html,/2\/200/); assert.match(html,/Chưa chấm/); assert.match(html,/0\.0%/);
});
test('rows and full context detail escape dataset and model HTML',()=>{
  const row={case_id:'Q1',question:'<img onerror=x>',state:'failed',gold:{answer:'<gold>'},answer:'<answer>',
    passages:[{text:'<source>',metadata:{search_text:'<enriched>'}}], supplied_context:[{text:'<clipped>'}],grading:{reason:'<reason>'},error:{detail:'<bad>'}};
  const html=renderCaseRows([row])+renderCaseDetail(row);
  for(const value of ['img','gold','answer','source','enriched','clipped','reason','bad']) assert.ok(!html.includes(`<${value}`));
  assert.match(html,/Rank 1/); assert.match(html,/Actual supplied context/);assert.match(html,/&lt;gold&gt;/);
});
test('compare requires matching corpus, dataset, selected cases and metric version',()=>{
  const a={dataset_hash:'d',source_hash:'s',selected_case_ids:['1','2'],metric_version:'m',state:'completed',progress:{done:2,total:2,failed:0},summary:{scored_case_ids:{mrr_at_k:['1','2']}},config:{retrieval:{top_k:8}}};
  assert.equal(compareRuns(a,{...a,config:{retrieval:{top_k:4}}}).compatible,true);
  assert.ok(compareRuns(a,{...a,config:{retrieval:{top_k:4}}}).differences.length);
  for(const change of [{source_hash:'x'},{dataset_hash:'x'},{selected_case_ids:['1']},{metric_version:'x'}]) assert.equal(compareRuns(a,{...a,...change}).compatible,false);
  for(const change of [{state:'cancelled'},{state:'invalidated'},{progress:{done:1,total:2,failed:0}},{summary:{scored_case_ids:{mrr_at_k:['1']}}}]) assert.equal(compareRuns(a,{...a,...change}).compatible,false);
});
test('upload parsing validates array, malformed JSON and size before posting',()=>{
  assert.throws(()=>parseDataset('{'),/JSON/);assert.throws(()=>parseDataset('{}'),/mảng/);
  assert.throws(()=>parseDataset('[]',11*1024*1024),/10 MiB/);
  assert.deepEqual(parseDataset('\ufeff[{"id":"Q1"}]'),[{id:'Q1'}]);
});
test('single, filtered and full run requests use backend filters, QA enables judge only',()=>{
  const fields={dataset_id:'d',mode:'qa',judge_enabled:true,top_k:'8',top_n:'50',case_ids:'Q1, Q2',difficulty:'hard',limit:'',concurrency:'1'};
  const c=buildRunConfig(fields); assert.deepEqual(c.filters.case_ids,['Q1','Q2']);assert.deepEqual(c.filters.difficulty,['hard']); assert.equal(c.judge_enabled,true);
  assert.deepEqual(buildRunConfig({...fields,case_ids:'',difficulty:'',mode:'retrieval'}).filters.case_ids,[]);
  assert.equal(buildRunConfig({...fields,mode:'retrieval'}).judge_enabled,false);
  assert.throws(()=>buildRunConfig({...fields,top_k:8,top_n:3}),/Top N/);
});
test('session deduplicates starts, follows 409 active run, and cancels on backend',async()=>{
  let resolve,starts=0,cancelled=false;const state=[];
  const api=async(path,options)=>{
    if(path==='/v1/benchmarks/runs'){starts++;await new Promise(r=>resolve=r);const err=new Error('active');err.status=409;err.data={detail:{run_id:'existing'}};throw err;}
    if(path.endsWith('/cases?offset=0&limit=50')) return {cases:[],total:1,next_offset:null};
    if(path.endsWith('/cancel'))cancelled=true;
    return {run_id:'existing',state:cancelled?'cancelled':'running',progress:{done:0,total:1}};
  };
  const session=new BenchmarkSession({api,onState:r=>state.push(r),remember:()=>{}});
  const first=session.start({});await session.start({});assert.equal(starts,1);resolve();await first;
  assert.equal(session.runId,'existing');await session.cancel();assert.equal(state.at(-1).state,'cancelled');session.destroy();
});
test('reopening reads persisted backend state; late response cannot replace selected run',async()=>{
  let release;const seen=[];
  const api=async path=>{
    if(path.endsWith('/old'))return new Promise(r=>release=r);
    if(path.includes('/cases?'))return {cases:[],next_offset:null};
    return {run_id:'new',state:'completed',progress:{done:1,total:1}};
  };
  const session=new BenchmarkSession({api,onState:r=>seen.push(r.run_id),remember:()=>{}});
  const old=session.open('old');await session.open('new');release({run_id:'old',state:'running'});await old;
  assert.deepEqual(seen,['new']);assert.equal(session.runId,'new');session.destroy();
});
