import {escapeHTML as e} from './format.mjs';
import {renderBenchmarkSummary,renderCaseRows,renderCaseDetail,compareRuns,parseDataset,buildRunConfig,terminal} from './benchmark-view.mjs';
const base='/v1/benchmarks',post=body=>({method:'POST',body:JSON.stringify(body)});

// Backend owns every result. This session only remembers a run ID and rejects stale responses.
export class BenchmarkSession {
  constructor({api,onState=()=>{},onCases=()=>{},onError=()=>{},remember=()=>{}}){Object.assign(this,{api,onState,onCases,onError,remember});this.runId=null;this.version=0;this.busy=false;this.timer=null;this.destroyed=false;this.offset=0;}
  async start(config){
    if(this.busy||this.destroyed)return;this.busy=true;
    try{const run=await this.api(`${base}/runs`,post(config));await this.open(run.run_id);}
    catch(error){if(error.status===409&&error.data?.detail?.run_id)await this.open(error.data.detail.run_id);else throw error;}
    finally{this.busy=false;}
  }
  async open(id){if(this.destroyed)return;this.runId=id;this.offset=0;this.version++;this.remember(id);clearTimeout(this.timer);return this.refresh();}
  async refresh(){
    const id=this.runId,ticket=this.version;clearTimeout(this.timer);if(!id||this.destroyed)return;
    const current=()=>!this.destroyed&&ticket===this.version&&id===this.runId;
    try{const run=await this.api(`${base}/runs/${encodeURIComponent(id)}`);if(!current())return;this.run=run;this.onState(run);
      const rows=await this.api(`${base}/runs/${encodeURIComponent(id)}/cases?offset=${this.offset}&limit=50`);if(!current())return;this.rows=rows;this.onCases(rows);
    }catch(error){if(current())this.onError(error);}
    finally{if(current()&&(!this.run||!terminal(this.run.state)))this.timer=setTimeout(()=>this.refresh(),2000);}
  }
  async cancel(){const id=this.runId,ticket=this.version;if(!id)return;const run=await this.api(`${base}/runs/${id}/cancel`,post({}));if(ticket===this.version){this.run=run;this.onState(run);await this.refresh();}}
  async page(offset){this.offset=offset;this.version++;await this.refresh();}
  destroy(){this.destroyed=true;this.version++;clearTimeout(this.timer);}
}

export function initBenchmark({api,notice,root,apiBase=''}){
  const $=s=>root.querySelector(s);let catalog=[],configuration={},dataset=null,history=[],rows=[],selected=null,detailTicket=0,uploading=false;
  const storage={get(){try{return localStorage.getItem('ai4life.benchmark.run');}catch{return null;}},set(id){try{localStorage.setItem('ai4life.benchmark.run',id);}catch{}}};
  const fail=error=>{ $('#bm-error').textContent=error.message;notice(error.message);};
  const listen=(id,event,fn)=>$(id).addEventListener(event,fn);
  const safe=fn=>async event=>{try{$('#bm-error').textContent='';await fn(event);}catch(error){fail(error);}};
  const session=new BenchmarkSession({api,remember:id=>storage.set(id),onError:fail,
    onState:run=>{selected=run;$('#bm-run-status').textContent=`${run.state} · ${run.config.mode==='qa'?'QA + retrieval':'Retrieval'}`;
      $('#bm-run-summary').innerHTML=renderBenchmarkSummary(run.summary,run.progress);
      $('#bm-cancel').disabled=terminal(run.state);$('#bm-resume').hidden=!run.recoverable;
      $('#bm-rerun').disabled=!terminal(run.state)||!run.progress.failed;
      $('#bm-manifest').textContent=JSON.stringify(run,null,2);
      $('#bm-run-error').textContent=run.error?JSON.stringify(run.error,null,2):'';
      for(const format of ['json','csv']){$(`#bm-export-${format}`).href=`${apiBase}${base}/runs/${run.run_id}/export?format=${format}`;$(`#bm-export-${format}`).hidden=false;}
    },onCases:data=>{rows=data.cases;renderRows();$('#bm-page').textContent=`${session.offset+1}–${Math.min(session.offset+50,data.total)} / ${data.total}`;
      $('#bm-prev').disabled=session.offset===0;$('#bm-next').disabled=data.next_offset===null;},
  });
  function renderRows(){const q=$('#bm-search').value.toLocaleLowerCase(),kind=$('#bm-result-filter').value;
    const filtered=rows.filter(c=>(!q||`${c.case_id} ${c.question}`.toLocaleLowerCase().includes(q))&&(!kind||kind==='failed'&&c.state==='failed'||kind==='image'&&c.needs_image||kind==='unmapped'&&['unmapped','unmapped_figure','partially_mapped'].includes(c.metrics?.retrieval?.mapping_status)));
    $('#bm-rows').innerHTML=renderCaseRows(filtered)||'<tr><td colspan="7">Không có câu phù hợp trong trang này.</td></tr>';
  }
  async function loadDataset(){const id=$('#bm-dataset').value;if(!id){dataset=null;return;}const data=await api(`${base}/datasets/${id}`);if($('#bm-dataset').value!==id)return;dataset=data;
    $('#bm-dataset-info').textContent=`${data.cases.length} câu · ${data.cases.filter(c=>c.needs_image).length} cần hình · ${data.cases.filter(c=>c.type==='unanswerable').length} không có đáp án trong nguồn`;
    for(const [selector,key]of [['#bm-difficulty','difficulty'],['#bm-type','type']]){const values=[...new Set(data.cases.map(c=>c[key]))].sort();$(selector).innerHTML='<option value="">Tất cả</option>'+values.map(v=>`<option value="${e(v)}">${e(v)}</option>`).join('');}
    $('#bm-dataset-preview').textContent=JSON.stringify(data.cases.slice(0,3),null,2);
  }
  async function refresh(){
    const previous=$('#bm-dataset').value;
    const [config,list]=await Promise.all([api(`${base}/config`),api(`${base}/datasets`)]);configuration=config;catalog=list.datasets;
    $('#bm-index').textContent=config.current_index?`${config.current_index.state} · ${config.current_index.source_uri||'Chưa có nguồn'} · ${config.current_index.processing_profile} · enrichment ${config.current_index.enrichment_enabled?'on':'off'}\nAnswer: ${config.answer_model} · Judge: ${config.judge_model} · Embedding: ${config.embedding_model}`:'Chưa có index. Chạy ingestion trước.';
    $('#bm-dataset').innerHTML=catalog.map(d=>`<option value="${e(d.id||'')}" ${d.valid?'':'disabled'}>${e(d.name)} · ${e(d.case_count??d.error)}</option>`).join('');
    if(catalog.some(d=>d.id===previous))$('#bm-dataset').value=previous;
    $('#bm-dataset-errors').textContent=catalog.filter(d=>!d.valid).map(d=>`${d.name}: ${d.error}`).join('\n');
    await Promise.all([loadDataset(),loadHistory()]);
  }
  async function loadHistory(){const data=await api(`${base}/runs`);history=data.runs;
    $('#bm-history').innerHTML=history.map(r=>`<button class="chunk-card" data-run="${e(r.run_id)}"><b>${e(r.dataset_name)} · ${e(r.state)}</b><small>${e(r.created_at)} · ${r.progress.done}/${r.progress.total} · ${e(r.config.mode)} · ${e(r.processing_profile)} · enrichment ${r.enrichment_enabled?'on':'off'}</small><span>${e(r.run_id)}</span></button>`).join('')||'<p>Chưa có run.</p>';
    $('#bm-compare-run').innerHTML='<option value="">Chọn run để so sánh</option>'+history.map(r=>`<option value="${e(r.run_id)}">${e(r.run_id.slice(0,8))} · ${e(r.config.mode)} · ${e(r.state)}</option>`).join('');
  }
  listen('#bm-form','submit',safe(async event=>{event.preventDefault();if(session.busy)return;const b=$('#bm-start');b.disabled=true;
    try{const fields=Object.fromEntries(new FormData(event.currentTarget));fields.judge_enabled=$('#bm-judge').checked;fields.expected_source_uri=configuration.current_index?.source_uri;
      await session.start(buildRunConfig(fields));await loadHistory();}finally{b.disabled=false;}}));
  listen('#bm-mode','change',()=>{$('#bm-judge').disabled=$('#bm-mode').value!=='qa';if($('#bm-judge').disabled)$('#bm-judge').checked=false;});
  listen('#bm-dataset','change',safe(loadDataset));listen('#bm-refresh','click',safe(refresh));
  listen('#bm-upload','change',safe(async event=>{const file=event.target.files?.[0];if(!file||uploading)return;uploading=true;event.target.disabled=true;
    try{if(file.size>10*1024*1024)throw new Error('File vượt quá 10 MiB.');const cases=parseDataset(await file.text(),file.size);
      const result=await api(`${base}/datasets`,post({name:file.name,cases}));await refresh();$('#bm-dataset').value=result.id;await loadDataset();}
    finally{uploading=false;event.target.disabled=false;event.target.value='';}}));
  listen('#bm-cancel','click',safe(()=>session.cancel()));listen('#bm-resume','click',safe(async()=>{await api(`${base}/runs/${session.runId}/resume`,post({}));await session.refresh();}));
  listen('#bm-history','click',safe(async event=>{const id=event.target.closest('[data-run]')?.dataset.run;if(id){detailTicket++;$('#bm-case-detail').textContent='Chọn câu để xem chi tiết.';await session.open(id);}}));
  listen('#bm-rows','click',safe(async event=>{const id=event.target.closest('[data-case]')?.dataset.case;if(!id)return;const ticket=++detailTicket,run=session.runId;
    $('#bm-case-detail').textContent='Đang đọc chi tiết…';const detail=await api(`${base}/runs/${run}/cases/${encodeURIComponent(id)}`);
    if(ticket===detailTicket&&run===session.runId)$('#bm-case-detail').innerHTML=renderCaseDetail(detail);}));
  listen('#bm-prev','click',safe(()=>session.page(Math.max(0,session.offset-50))));listen('#bm-next','click',safe(()=>session.page(session.offset+50)));
  listen('#bm-search','input',renderRows);listen('#bm-result-filter','change',renderRows);
  listen('#bm-rerun','click',safe(async()=>{if(!selected||session.busy)return;const parent=selected;let offset=0,failed=[];
    do{const data=await api(`${base}/runs/${parent.run_id}/cases?offset=${offset}&limit=200`);failed.push(...data.cases.filter(c=>c.state==='failed').map(c=>c.case_id));offset=data.next_offset;}while(offset!==null);
    if(!failed.length)throw new Error('Không có câu lỗi để chạy lại.');await session.start({...parent.config,parent_run_id:parent.run_id,filters:{case_ids:failed}});await loadHistory();}));
  listen('#bm-compare','click',safe(async()=>{if(!selected||!$('#bm-compare-run').value)throw new Error('Chọn hai run để so sánh.');const left=selected,right=await api(`${base}/runs/${$('#bm-compare-run').value}`),comparison=compareRuns(left,right);
    $('#bm-comparison').innerHTML=`<p>${comparison.compatible?'Cùng dataset, nguồn và tập câu hỏi.':'Không so sánh điểm trực tiếp: '+e(comparison.reasons.join(', '))}</p><h4>Khác biệt cấu hình</h4><pre>${e(JSON.stringify(comparison.differences,null,2))}</pre>${comparison.compatible?`<div class="two-column"><section><h4>${e(left.run_id.slice(0,8))}</h4>${renderBenchmarkSummary(left.summary,left.progress)}</section><section><h4>${e(right.run_id.slice(0,8))}</h4>${renderBenchmarkSummary(right.summary,right.progress)}</section></div>`:''}`;}));
  const ready=refresh().then(()=>{const id=storage.get();if(id)return session.open(id);}).catch(fail);
  return {refresh:()=>refresh().catch(fail),destroy:()=>session.destroy(),ready,session};
}
