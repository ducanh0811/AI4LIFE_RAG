import {escapeHTML as e,duration} from './format.mjs';

const metricLabels={evidence_recall_at_k:'Evidence recall@K',evidence_hit_at_k:'Evidence hit@K',mrr_at_k:'MRR@K',page_hit_at_k:'Page hit@K · proxy',correctness:'Correctness · judge',faithfulness:'Faithfulness · judge',lexical_key_fact_coverage:'Key facts · lexical proxy',citation_reference_validity:'Citation references · proxy',correct_abstention:'Correct abstention',false_abstention:'False abstention'};
const pct=v=>v===null||v===undefined?'Chưa chấm':`${(v*100).toFixed(1)}%`;
const dump=v=>`<pre>${e(typeof v==='string'?v:JSON.stringify(v??null,null,2))}</pre>`;
export const terminal=state=>['completed','completed_with_errors','cancelled','failed','invalidated'].includes(state);

export function parseDataset(text,size=new TextEncoder().encode(text).length){
  if(size>10*1024*1024)throw new Error('File vượt quá 10 MiB.');
  let cases;try{cases=JSON.parse(text.replace(/^\uFEFF/,''));}catch{throw new Error('JSON không hợp lệ.');}
  if(!Array.isArray(cases)||!cases.length)throw new Error('Dataset phải là mảng câu hỏi không rỗng.');
  return cases;
}
export function buildRunConfig(f){
  const int=(v,fallback)=>v===''||v===undefined?fallback:Number(v);
  const top_k=int(f.top_k,8),top_n=int(f.top_n,50),concurrency=int(f.concurrency,1);
  if(!Number.isInteger(top_k)||top_k<1||top_k>50)throw new Error('Top K từ 1 đến 50.');
  if(!Number.isInteger(top_n)||top_n<top_k||top_n>500)throw new Error('Top N phải ≥ Top K và ≤ 500.');
  if(!Number.isInteger(concurrency)||concurrency<1||concurrency>4)throw new Error('Concurrency từ 1 đến 4.');
  if(!f.dataset_id)throw new Error('Chọn dataset trước khi chạy.');
  const split=v=>(v||'').split(',').map(s=>s.trim()).filter(Boolean);
  return {dataset_id:f.dataset_id,mode:f.mode||'retrieval',judge_enabled:f.mode==='qa'&&!!f.judge_enabled,
    retrieval:{mode:f.retrieval_mode||'hybrid',top_k,top_n},concurrency,
    filters:{difficulty:split(f.difficulty),types:split(f.types),case_ids:split(f.case_ids),
      needs_image:f.needs_image==='true'?true:f.needs_image==='false'?false:null,
      min_hops:int(f.min_hops,null),max_hops:int(f.max_hops,null),limit:int(f.limit,null),partition:f.partition||'full'},
    ...(f.expected_source_uri?{expected_source_uri:f.expected_source_uri}:{})};
}
export function renderBenchmarkSummary(summary={},progress={}){
  const primary=new Set(['evidence_recall_at_k','mrr_at_k','correctness','faithfulness']);
  const cards=advanced=>Object.entries(metricLabels).filter(([key])=>primary.has(key)!==advanced).map(([key,label])=>{const m=summary.metrics?.[key];return `<div class="bm-metric"><span>${e(label)}</span><strong>${pct(m?.mean)}</strong><small>${m?.scored??0} câu đã chấm</small></div>`;}).join('');
  const p=progress.total?Math.min(100,(progress.done||0)/progress.total*100):0;
  return `<p><b>${progress.done||0}/${progress.total||0}</b> câu đã lưu · ${progress.failed||0} lỗi</p><progress value="${p}" max="100" aria-label="Benchmark progress"></progress><div class="bm-metrics">${cards(false)}</div><details><summary>Chỉ số bổ sung và cách tính</summary><div class="bm-metrics">${cards(true)}</div>
    <p class="muted fine">Recall chỉ tính trích dẫn ánh xạ được vào nguồn. Page hit là proxy; câu cần hình hoặc chưa ánh xạ không tự nhận điểm 0. Điểm QA ngữ nghĩa cần bật judge.</p>
    </details><p class="muted">Latency p50 ${duration(summary.latency_ms?.p50)} · p95 ${duration(summary.latency_ms?.p95)} (${summary.latency_ms?.sample_count??0} mẫu) · LLM tokens ${summary.usage?.total_tokens??'Chưa có usage đầy đủ'}</p>`;
}
export function renderCaseRows(cases){return cases.map(c=>`<tr><td><button class="text-button" data-case="${e(c.case_key||c.case_id)}">${e(c.case_id)}</button></td><td class="bm-question">${e(c.question)}</td><td>${e(c.state)}</td><td>${e(c.difficulty)} · ${e(c.type)}${c.needs_image?' · hình':''} · ${e(c.hops)} hops</td><td>${pct(c.metrics?.retrieval?.evidence_recall_at_k)}</td><td>${pct(c.metrics?.qa?.correctness)}</td><td>${e(c.error?.stage||'')}</td></tr>`).join('');}
export function renderCaseDetail(c){return `<h3>${e(c.case_id)} · ${e(c.state)}${c.agentic?.branch?` · ${e(c.agentic.branch)} (${e(c.agentic.llm_calls??0)} LLM calls · ${duration(c.timings?.answer_ms)})`:''}</h3>${dump(c.question)}<div class="two-column"><section><h4>Đáp án chuẩn / gold</h4>${dump(c.gold)}</section><section><h4>Câu trả lời thực tế</h4>${dump(c.answer)}</section></div>
  ${c.error?`<div class="error"><h4>Lỗi</h4>${dump(c.error)}</div>`:''}<h4>Metrics / agentic / timings / usage</h4>${dump({metrics:c.metrics,agentic:c.agentic,timings:c.timings,usage:c.usage})}
  <h4>Ranked retrieval chunks</h4>${(c.passages||[]).map((p,i)=>`<details><summary>Rank ${i+1} · ${e(p.chunk_id)} · score ${e(p.score)} · trang ${e((p.metadata?.pages||[]).join(', '))}</summary><h4>Source text</h4>${dump(p.text??p.source_text)}<h4>Enriched search text</h4>${dump(p.metadata?.search_text??p.search_text)}<h4>Metadata / provenance</h4>${dump(p.metadata)}</details>`).join('')||'<p>Chưa có nguồn truy xuất.</p>'}
  <details open><summary>Actual supplied context · đúng context đã gửi model</summary>${dump(c.supplied_context)}</details><details><summary>Judge verdict / reasons</summary>${dump(c.grading)}</details>`;}
export function compareRuns(left,right){
  const selected=r=>JSON.stringify([...(r.selected_case_ids||[])].sort());
  const reasons=['dataset_hash','source_hash','metric_version'].filter(k=>left[k]!==right[k]);
  if(selected(left)!==selected(right))reasons.push('selected_case_ids');
  const complete=r=>r.state==='completed'&&r.progress?.done===r.selected_case_ids?.length&&r.progress?.total===r.selected_case_ids?.length&&!r.progress?.failed;
  if(!complete(left)||!complete(right))reasons.push('incomplete_or_invalidated_run');
  const scored=r=>r.summary?.scored_case_ids;
  if(!scored(left)||!scored(right)||JSON.stringify(scored(left))!==JSON.stringify(scored(right)))reasons.push('scored_case_ids');
  const flatten=(v,path='',result={})=>{for(const [k,x]of Object.entries(v||{})){const p=path?`${path}.${k}`:k;if(x&&typeof x==='object'&&!Array.isArray(x))flatten(x,p,result);else result[p]=x;}return result;};
  const a=flatten({config:left.config,profile:left.processing_profile,enrichment:left.enrichment_enabled,answer_model:left.answer_model,judge_model:left.judge_model}),b=flatten({config:right.config,profile:right.processing_profile,enrichment:right.enrichment_enabled,answer_model:right.answer_model,judge_model:right.judge_model});
  const differences=[...new Set([...Object.keys(a),...Object.keys(b)])].filter(k=>JSON.stringify(a[k])!==JSON.stringify(b[k])).map(key=>({key,left:a[key],right:b[key]}));
  return {compatible:reasons.length===0,reasons,differences};
}
