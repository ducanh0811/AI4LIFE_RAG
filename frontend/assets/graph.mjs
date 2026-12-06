/** A bounded view of relationships actually returned by Neo4j. */
export function graphWindow(graph, {offset=0, limit=40, type='NEXT', query=''} = {}) {
  const needle = query.toLowerCase().trim();
  const filtered = (graph.chunks || []).filter(node => {
    const p = node.properties || {};
    return !needle || `${p.chunk_id} ${p.ordinal} ${p.source_uri || ''}`.toLowerCase().includes(needle);
  }).sort((a,b) => (a.properties.ordinal ?? 0) - (b.properties.ordinal ?? 0));
  const start = Math.max(0, Math.min(offset, Math.max(0, filtered.length-1)));
  const chunks = filtered.slice(start, start + limit);
  const visible = new Set(chunks.map(node => node.properties.chunk_id));
  visible.add(graph.document?.properties?.graph_node_id || 'document');
  const edges = (graph.relationships || []).filter(edge => (!type || edge.type === type)
    && visible.has(edge.source) && visible.has(edge.target));
  return {chunks, edges, total:filtered.length, offset:start};
}

export async function readGraph(api, requestedId='') {
  let id = requestedId.trim();
  if (!id) {
    const current = await api('/v1/documents/current');
    if (current.state !== 'ready') throw new Error('Ingestion chưa hoàn tất; graph sẽ sẵn sàng sau bước ghi Neo4j.');
    id = current.ingestion_job_id;
  }
  const data = await api(`/v1/documents/ingestion-jobs/${encodeURIComponent(id)}/graph`);
  return {id,data};
}

export function initGraph({api}) {
  const $ = selector => document.querySelector(selector);
  let graph = null, offset = 0, busy = false, requestId = 0;
  const size = 40;
  const svgNS = 'http://www.w3.org/2000/svg';
  function svg(tag, attributes={}, text) {
    const element = document.createElementNS(svgNS, tag);
    for (const [key,value] of Object.entries(attributes)) element.setAttribute(key,String(value));
    if (text !== undefined) element.textContent = text;
    return element;
  }
  function detail(title, data) {
    $('#graph-detail-title').textContent = title;
    $('#graph-properties').textContent = JSON.stringify(data, null, 2);
  }
  function render() {
    if (!graph) return;
    const view = graphWindow(graph, {offset,limit:size,type:$('#graph-relation').value,query:$('#graph-search').value});
    offset = view.offset;
    const surface = $('#neo4j-canvas');
    const rows = Math.ceil(view.chunks.length / 5), height = Math.max(300, 170 + rows*125);
    surface.setAttribute('viewBox',`0 0 1100 ${height}`);
    surface.replaceChildren();
    const defs = svg('defs');
    for (const [id,fill] of [['graph-next-arrow','#5e843d'],['graph-contains-arrow','#94a3b8']]) {
      const marker = svg('marker',{id,viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:7,markerHeight:7,orient:'auto-start-reverse'});
      marker.append(svg('path',{d:'M 0 0 L 10 5 L 0 10 z',fill})); defs.append(marker);
    }
    surface.append(defs);
    const positions = new Map([['document',{x:550,y:55}]]);
    view.chunks.forEach((node,i) => {
      const row=Math.floor(i/5), column=row%2 ? 4-i%5 : i%5;
      positions.set(node.properties.chunk_id,{x:110+column*220,y:190+row*125});
    });
    const docId = graph.document?.properties?.graph_node_id || 'document';
    positions.set(docId,{x:550,y:55});
    for (const edge of view.edges) {
      const from=positions.get(edge.source), to=positions.get(edge.target);
      if (!from || !to) continue;
      const contains=edge.type === 'CONTAINS';
      const dx=to.x-from.x, dy=to.y-from.y, length=Math.hypot(dx,dy) || 1;
      const a={x:from.x+dx/length*38,y:from.y+dy/length*30};
      const b={x:to.x-dx/length*46,y:to.y-dy/length*32};
      const line=svg('path',{d:`M${a.x},${a.y} L${b.x},${b.y}`,fill:'none',stroke:contains?'#94a3b8':'#5e843d','stroke-width':contains?1.4:2.2,
        'stroke-dasharray':contains?'5 4':'none','marker-end':`url(#graph-${contains?'contains':'next'}-arrow)`});
      line.classList.add('graph-edge');
      line.append(svg('title',{},`${edge.type}: ${edge.source} → ${edge.target}`));
      line.addEventListener('click', () => detail(edge.type,edge));
      surface.append(line);
      if (!contains) surface.append(svg('text',{x:(a.x+b.x)/2,y:(a.y+b.y)/2-8,'text-anchor':'middle',class:'graph-edge-label'},'NEXT'));
    }
    function node(identity, label, properties, isDocument=false) {
      const p=positions.get(identity), group=svg('g',{transform:`translate(${p.x},${p.y})`,tabindex:0,role:'button','aria-label':`${label}: ${identity}`});
      group.classList.add('graph-node');
      group.append(svg('rect',{x:-76,y:-28,width:152,height:56,rx:isDocument?12:28,fill:isDocument?'#182f29':'#e8f1db',stroke:isDocument?'#182f29':'#7d9f56'}));
      group.append(svg('text',{'text-anchor':'middle',y:-2,fill:isDocument?'#fff':'#213524',class:'graph-node-title'},label));
      group.append(svg('text',{'text-anchor':'middle',y:15,fill:isDocument?'#d4e6bf':'#5c7050',class:'graph-node-id'},identity === docId?'Document':identity.slice(0,12)));
      group.append(svg('title',{},identity));
      const choose=() => {surface.querySelectorAll('.selected').forEach(el=>el.classList.remove('selected'));group.classList.add('selected');detail(label,properties);};
      group.addEventListener('click',choose);
      group.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();choose();}});
      surface.append(group);
    }
    if (graph.document?.properties) node(docId,'Document',graph.document.properties,true);
    view.chunks.forEach(chunk => node(chunk.properties.chunk_id,`Chunk #${chunk.properties.ordinal}`,chunk.properties));
    $('#graph-page').textContent = view.total ? `${offset+1}–${offset+view.chunks.length} / ${view.total} chunks · ${view.edges.length} quan hệ trong khung` : 'Không có chunk phù hợp';
    $('#graph-prev').disabled=offset===0; $('#graph-next').disabled=offset+size>=view.total;
    const counts = graph.relationships.reduce((acc,edge)=>{acc[edge.type]=(acc[edge.type]||0)+1;return acc;},{});
    $('#graph-counts').textContent = `${graph.chunks.length+1} nodes · ${graph.relationships.length} relationships · NEXT ${counts.NEXT||0} · CONTAINS ${counts.CONTAINS||0}`;
    $('#graph-edge-list').replaceChildren(...view.edges.map(edge => {
      const button=document.createElement('button'); button.type='button'; button.className='graph-edge-button';
      button.textContent=`${edge.type} · ${edge.source.slice(0,10)} → ${edge.target.slice(0,10)}`;
      button.addEventListener('click',()=>detail(edge.type,edge)); return button;
    }));
  }

  async function refresh() {
    if (busy) return;
    busy = true;
    const ticket = ++requestId;
    $('#graph-refresh').disabled = true;
    $('#graph-status').textContent = 'Đang đọc graph từ Neo4j…';
    try {
      const {id,data} = await readGraph(api, $('#graph-job-id').value);
      if (ticket !== requestId) return;
      graph = data; offset=0;
      $('#graph-empty').hidden=true; $('#graph-content').hidden=false;
      $('#graph-status').textContent=`Neo4j · ${id} · Cập nhật ${new Date().toLocaleTimeString('vi-VN')}`;
      detail('Chọn node hoặc quan hệ', {ingestion_job_id:id});
      render();
    } catch (error) {
      graph = null;
      $('#graph-content').hidden=true; $('#graph-empty').hidden=false;
      $('#graph-empty').textContent = `Chưa đọc được graph. ${error.message} Nếu ingestion còn chạy, hãy kiểm tra lại sau bước Neo4j.`;
      $('#graph-status').textContent='Graph chưa sẵn sàng';
    } finally {busy=false; $('#graph-refresh').disabled=false;}
  }
  $('#graph-form').addEventListener('submit', event=>{event.preventDefault();refresh();});
  $('#graph-relation').addEventListener('change',render);
  $('#graph-search').addEventListener('input',()=>{offset=0;render();});
  $('#graph-prev').addEventListener('click',()=>{offset=Math.max(0,offset-size);render();});
  $('#graph-next').addEventListener('click',()=>{offset+=size;render();});
  return {refresh};
}
