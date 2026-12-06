import test from 'node:test';
import assert from 'node:assert/strict';
import {initIngestion} from '../frontend/assets/ingestion.mjs';

test('catalog failure replaces loading text and Refresh files can recover', async () => {
  const previous=globalThis.document, elements=new Map();
  function element(selector) {
    if(!elements.has(selector)) elements.set(selector,{
      value:'',textContent:'',disabled:false,hidden:false,children:[],listeners:{},
      addEventListener(name,callback){this.listeners[name]=callback;},
      replaceChildren(...children){this.children=children;this.value=children[0]?.value || '';},
    });
    return elements.get(selector);
  }
  globalThis.document={querySelector:element,createElement:()=>({})};
  element('#source-preview').textContent='Reading files...';
  element('#start-ingestion').disabled=true;
  let broken=true;
  const api=async path=>{
    if(path.endsWith('/current')) throw new Error('No current file');
    if(path.endsWith('/sources')) {
      if(broken) throw new Error('catalog unavailable');
      return {sources:[{source_uri:'local://demo.md',name:'demo.md',size_bytes:12}]};
    }
    return {text:'Demo Markdown',name:'demo.md'};
  };
  try {
    initIngestion({api,post:()=>({}),notice:()=>{}});
    await new Promise(resolve=>setImmediate(resolve));
    assert.equal(element('#start-ingestion').disabled,true);
    assert.match(element('#source-preview').textContent,/catalog unavailable/);
    assert.doesNotMatch(element('#source-preview').textContent,/Reading files/);
    broken=false;
    await element('#refresh-sources').listeners.click();
    assert.equal(element('#source-uri').children.length,1);
    assert.equal(element('#start-ingestion').disabled,false);
    assert.equal(element('#source-preview').textContent,'Demo Markdown');
  } finally {
    globalThis.document=previous;
  }
});
