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

export function edgeGeometry(from,to) {
  const dx=to.x-from.x,dy=to.y-from.y,distance=Math.hypot(dx,dy)||1;
  const start={x:from.x+dx/distance*from.radius,y:from.y+dy/distance*from.radius};
  const end={x:to.x-dx/distance*(to.radius+4),y:to.y-dy/distance*(to.radius+4)};
  let angle=Math.atan2(dy,dx)*180/Math.PI;
  if(angle>90) angle-=180;
  if(angle< -90) angle+=180;
  return {start,end,angle,x:(start.x+end.x)/2,y:(start.y+end.y)/2};
}

/** Deterministic spring layout; only stored relationships exert link forces. */
export function networkLayout(nodes,edges,width=1100,height=780) {
  const positions=new Map(nodes.map((node,i)=>{
    const count=Math.max(1,nodes.length-1);
    const angle=(i-1)*2*Math.PI/count-Math.PI/2;
    const spread=i?(count>22 && i%2 ? 180 : 300):0;
    return [node.id,{...node,x:width/2+Math.cos(angle)*spread,y:height/2+Math.sin(angle)*spread}];
  }));
  const points=[...positions.values()];
  for(let step=0;step<400;step++) {
    const forces=new Map(points.map(p=>[p.id,{x:(width/2-p.x)*0.005,y:(height/2-p.y)*0.005}]));
    for(let i=0;i<points.length;i++) for(let j=i+1;j<points.length;j++) {
      const a=points[i],b=points[j],dx=b.x-a.x,dy=b.y-a.y,d=Math.max(1,Math.hypot(dx,dy));
      const force=Math.min(18,6500/(d*d));
      forces.get(a.id).x-=dx/d*force; forces.get(a.id).y-=dy/d*force;
      forces.get(b.id).x+=dx/d*force; forces.get(b.id).y+=dy/d*force;
    }
    for(const edge of edges) {
      const a=positions.get(edge.source),b=positions.get(edge.target);
      if(!a||!b) continue;
      const dx=b.x-a.x,dy=b.y-a.y,d=Math.max(1,Math.hypot(dx,dy));
      const force=(d-(edge.type==='NEXT'?145:265))*0.018;
      forces.get(a.id).x+=dx/d*force; forces.get(a.id).y+=dy/d*force;
      forces.get(b.id).x-=dx/d*force; forces.get(b.id).y-=dy/d*force;
    }
    for(const p of points) {
      const f=forces.get(p.id);
      p.x+=Math.max(-5,Math.min(5,f.x)); p.y+=Math.max(-5,Math.min(5,f.y));
      if(p.kind==='document'||p.id==='document') {p.x=width/2;p.y=height/2;}
    }
    for(let i=0;i<points.length;i++) for(let j=i+1;j<points.length;j++) {
      const a=points[i],b=points[j],dx=b.x-a.x,dy=b.y-a.y,d=Math.max(.01,Math.hypot(dx,dy));
      const overlap=a.radius+b.radius+20-d;
      if(overlap>0) {
        a.x-=dx/d*overlap/2; a.y-=dy/d*overlap/2;
        b.x+=dx/d*overlap/2; b.y+=dy/d*overlap/2;
      }
    }
    for(const p of points) {
      p.x=Math.max(p.radius+20,Math.min(width-p.radius-20,p.x));
      p.y=Math.max(p.radius+20,Math.min(height-p.radius-20,p.y));
    }
  }
  return positions;
}

export function initGraph({api}) {
  const $ = selector => document.querySelector(selector);
  let graph = null, offset = 0, busy = false, requestId = 0;
  const size = 40;
  const svgNS = 'http://www.w3.org/2000/svg';
  let camera={x:0,y:0,scale:1}, applyCamera=()=>{};
  const palette={document:['#59b8ee','#419ed3'],prose:['#ff7770','#e65e59'],table:['#ffda62','#e8b72c'],list:['#69cfa3','#4eb78a'],code:['#b59bea','#9877d3'],other:['#a5b5c6','#8399ae']};
  function zoom(factor) {
    const scale=Math.max(.35,Math.min(3,camera.scale*factor)), ratio=scale/camera.scale;
    camera.x=550-(550-camera.x)*ratio; camera.y=390-(390-camera.y)*ratio; camera.scale=scale; applyCamera();
  }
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
    surface.setAttribute('viewBox','0 0 1100 780');
    surface.replaceChildren();
    camera={x:0,y:0,scale:1};
    const docId=graph.document?.properties?.graph_node_id || 'document';
    const nodes=[];
    if(graph.document?.properties) nodes.push({id:docId,radius:44,label:'Document',kind:'document',properties:graph.document.properties});
    for(const chunk of view.chunks) {
      const p=chunk.properties;
      nodes.push({id:p.chunk_id,radius:34,label:`Chunk #${p.ordinal}`,kind:p.content_type || 'prose',properties:p});
    }
    const positions=networkLayout(nodes,view.edges),defs=svg('defs'),world=svg('g',{class:'graph-world'});
    for(const [type,color] of [['NEXT','#65c99d'],['CONTAINS','#66b8ed']]) {
      const marker=svg('marker',{id:`graph-${type}-arrow`,viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:5,markerHeight:5,orient:'auto'});
      marker.append(svg('path',{d:'M 0 0 L 10 5 L 0 10 z',fill:color})); defs.append(marker);
    }
    surface.append(defs,world);
    applyCamera=()=>world.setAttribute('transform',`translate(${camera.x} ${camera.y}) scale(${camera.scale})`);
    const edgeElements=[],nodeElements=new Map();
    for(const edge of view.edges) {
      if(!positions.has(edge.source)||!positions.has(edge.target)) continue;
      const color=edge.type==='NEXT'?'#65c99d':'#66b8ed';
      const group=svg('g',{class:'graph-edge',tabindex:0,role:'button','aria-label':`${edge.type}: ${edge.source} to ${edge.target}`});
      const line=svg('path',{fill:'none',stroke:color,'stroke-width':3,'marker-end':`url(#graph-${edge.type}-arrow)`});
      const label=svg('text',{'text-anchor':'middle',dy:-5,class:'graph-edge-label'},edge.type);
      group.append(line,label,svg('title',{},`${edge.type}: ${edge.source} to ${edge.target}`));
      const choose=()=>detail(edge.type,edge);
      group.addEventListener('click',choose);
      group.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();choose();}});
      world.append(group); edgeElements.push({edge,line,label});
    }
    let suppressClick=false;
    for(const item of nodes) {
      const p=positions.get(item.id),[fill,stroke]=palette[item.kind] || palette.other;
      const group=svg('g',{'data-node-id':item.id,tabindex:0,role:'button','aria-label':`${item.label}: ${item.id}`,class:'graph-node'});
      group.append(svg('circle',{r:item.radius,fill,stroke,'stroke-width':2}));
      group.append(svg('text',{'text-anchor':'middle',y:-3,class:'graph-node-title'},item.label));
      group.append(svg('text',{'text-anchor':'middle',y:13,class:'graph-node-id'},item.kind==='document'?'Source file':item.kind));
      group.append(svg('title',{},`${item.label}\n${item.properties.heading_path?.join(' / ') || item.id}`));
      const choose=()=>{surface.querySelectorAll('.selected').forEach(el=>el.classList.remove('selected'));group.classList.add('selected');detail(item.label,item.properties);};
      group.addEventListener('click',()=>{if(!suppressClick) choose();});
      group.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();choose();}});
      nodeElements.set(item.id,group); world.append(group);
    }
    function draw() {
      for(const [id,element] of nodeElements) {
        const p=positions.get(id); element.setAttribute('transform',`translate(${p.x},${p.y})`);
      }
      for(const {edge,line,label} of edgeElements) {
        const g=edgeGeometry(positions.get(edge.source),positions.get(edge.target));
        line.setAttribute('d',`M${g.start.x},${g.start.y} L${g.end.x},${g.end.y}`);
        label.setAttribute('transform',`translate(${g.x},${g.y}) rotate(${g.angle})`);
      }
    }
    function point(event) {
      return new DOMPoint(event.clientX,event.clientY).matrixTransform(surface.getScreenCTM().inverse());
    }
    let drag=null;
    surface.onpointerdown=event=>{
      if(event.button!==0) return;
      const target=event.target.closest('[data-node-id]'),p=point(event);
      drag={id:target?.dataset.nodeId,last:p,start:p}; suppressClick=false;
      (target || event.target.closest('.graph-edge') || surface).setPointerCapture(event.pointerId); surface.classList.add('dragging');
    };
    surface.onpointermove=event=>{
      if(!drag) return;
      const p=point(event),dx=p.x-drag.last.x,dy=p.y-drag.last.y;
      if(Math.hypot(p.x-drag.start.x,p.y-drag.start.y)>3) suppressClick=true;
      if(drag.id) {const node=positions.get(drag.id);node.x+=dx/camera.scale;node.y+=dy/camera.scale;draw();}
      else {camera.x+=dx;camera.y+=dy;applyCamera();}
      drag.last=p;
    };
    surface.onpointerup=surface.onpointercancel=()=>{drag=null;surface.classList.remove('dragging');};
    surface.onwheel=event=>{
      event.preventDefault();
      const p=point(event),scale=Math.max(.35,Math.min(3,camera.scale*Math.exp(-event.deltaY*.0015))),ratio=scale/camera.scale;
      camera.x=p.x-(p.x-camera.x)*ratio;camera.y=p.y-(p.y-camera.y)*ratio;camera.scale=scale;applyCamera();
    };
    draw(); applyCamera();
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
  $('#graph-zoom-in').addEventListener('click',()=>zoom(1.25));
  $('#graph-zoom-out').addEventListener('click',()=>zoom(.8));
  $('#graph-fit').addEventListener('click',()=>{camera={x:0,y:0,scale:1};applyCamera();});
  $('#graph-form').addEventListener('submit', event=>{event.preventDefault();refresh();});
  $('#graph-relation').addEventListener('change',render);
  $('#graph-search').addEventListener('input',()=>{offset=0;render();});
  $('#graph-prev').addEventListener('click',()=>{offset=Math.max(0,offset-size);render();});
  $('#graph-next').addEventListener('click',()=>{offset+=size;render();});
  return {refresh};
}
