(() => {
  'use strict';
  const families = [
    {id:'block', title:'Block causal', note:'Each global layer stores the KV it already computes; later chunks read this cache.'},
    {id:'layer', title:'Rolling causal · layer-specific KV (Ours)', note:'The same memory tokens feed a different KV projection for each layer.'},
    {id:'shared', title:'Rolling causal · shared KV', note:'One projection of the memory tokens supplies the same historical KV to every layer.'}
  ];
  const escape = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
  const label = (x,y,lines,cls='') => `<text class="ra-text ${cls}" x="${x}" y="${y}" text-anchor="middle">${lines.map((line,i)=>`<tspan x="${x}" dy="${i?15:0}">${escape(line)}</tspan>`).join('')}</text>`;
  const box = (x,y,w,h,cls,lines) => `<rect class="${cls}" x="${x}" y="${y}" width="${w}" height="${h}" rx="5"/>${label(x+w/2,y+h/2-(lines.length-1)*7.5+4,lines,cls==='ra-projection'?'ra-project-label':cls==='ra-cache'?'ra-cache-label':'')}`;
  function draw(family, compact, storage=false) {
    const id=family.id, m=`ra-${storage?'storage-':''}${id}`, rolling=id!=='block';
    const c=storage
      ? {w:360,h:334,left:10,lw:106,right:260,rw:90,ys:[250,180,110],bh:30,memory:35,mh:38,input:314,px:150,pw:86,ph:34,bus:130,fan:248,shade:143,sw:100,shadeTop:96,shadeHeight:198}
      : compact
      ? {w:360,h:386,left:10,lw:106,right:260,rw:90,ys:[296,210,124],bh:34,memory:45,mh:42,input:366,px:150,pw:86,ph:36,bus:130,fan:248,shade:143,sw:100,shadeTop:106,shadeHeight:239}
      : {w:800,h:300,left:30,lw:180,right:590,rw:180,ys:[224,161,98],bh:30,memory:32,mh:38,input:276,px:365,pw:135,ph:34,bus:300,fan:545,shade:350,sw:165,shadeTop:82,shadeHeight:182};
    const past=c.left+c.lw/2, next=c.right+c.rw/2;
    const centers=c.ys.map(y=>y+c.bh/2), memoryMid=c.memory+c.mh/2;
    const path=(d,kind='history',arrow=true)=>`<path d="${d}" class="ra-path ra-${kind}"${arrow?` marker-end="url(#${m}-${kind})"`:''}/>`;
    const retention=storage?(rolling?' Strong outlines mark the memory tokens that must be kept; KV projections can be recomputed.':' Strong outlines mark all per-layer KV caches that must be kept.') : '';
    let s=`<svg viewBox="0 0 ${c.w} ${c.h}" role="img" aria-labelledby="${m}-title ${m}-desc"><title id="${m}-title">${family.title}</title><desc id="${m}-desc">${family.note} The previous chunk finishes its three global layers on the left. The current chunk runs its global layers on the right. ${rolling?'Shaded amber boxes are the historical key and value projections.':'Blue boxes store the keys and values already computed within each global layer.'}${retention}</desc><defs>${['history','forward'].map(kind=>`<marker id="${m}-${kind}" markerWidth="6" markerHeight="6" refX="5.5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" class="ra-arrow-${kind}"/></marker>`).join('')}</defs>`;
    s+=label(past,18,['Previous chunk'],'ra-column-label')+label(next,18,['Current chunk'],'ra-column-label');
    s+=`<rect class="${rolling?'ra-projection-region':'ra-cache-region'}" x="${c.shade}" y="${c.shadeTop}" width="${c.sw}" height="${c.shadeHeight}" rx="8"/>`;
    const operation=rolling?'projection'+(id==='shared'?'':'s'):'caches';
    s+=label(c.px+c.pw/2,compact?78:68,compact?['Historical KV',operation]:['Historical KV '+operation],rolling?'ra-region-label':'ra-cache-heading');
    s+=path(`M${past},${c.input} V${c.ys[0]+c.bh}`,'forward');
    s+=path(`M${next},${c.input} V${c.ys[0]+c.bh}`,'forward');
    for(let i=0;i<2;i++) {
      s+=path(`M${past},${c.ys[i]} V${c.ys[i+1]+c.bh}`,'forward');
      s+=path(`M${next},${c.ys[i]} V${c.ys[i+1]+c.bh}`,'forward');
    }
    s+=path(`M${past},${c.ys[2]} V${c.memory+c.mh}`,'forward');
    s+=path(`M${next},${c.ys[2]} V${compact?89:69}`,'forward');
    if(id==='block') {
      centers.forEach(y=>{
        s+=path(`M${c.left+c.lw},${y} H${c.px}`);
        s+=label((c.left+c.lw+c.px)/2,y-6,['KV'],'ra-small');
        s+=path(`M${c.px+c.pw},${y} H${c.right}`);
      });
    } else {
      const destination=id==='shared'?centers[1]:centers[0];
      s+=path(`M${c.left+c.lw},${memoryMid} H${c.bus} V${destination}`,'history',false);
      if(id==='shared') {
        s+=path(`M${c.bus},${centers[1]} H${c.px}`);
        s+=path(`M${c.px+c.pw},${centers[1]} H${c.fan}`,'history',false);
        s+=path(`M${c.fan},${centers[2]} V${centers[0]}`,'history',false);
        centers.forEach(y=>{s+=path(`M${c.fan},${y} H${c.right}`);});
      } else {
        centers.forEach(y=>{
          s+=`<circle cx="${c.bus}" cy="${y}" r="3" class="ra-junction"/>`;
          s+=path(`M${c.bus},${y} H${c.px}`);
          s+=path(`M${c.px+c.pw},${y} H${c.right}`);
        });
      }
    }
    c.ys.forEach((y,i)=>{
      s+=box(c.left,y,c.lw,c.bh,'ra-layer',[`Global layer ${i+1}`]);
      s+=box(c.right,y,c.rw,c.bh,'ra-layer',compact?[`Layer ${i+1}`]:[`Global layer ${i+1}`]);
    });
    s+=box(c.left,c.memory,c.lw,c.mh,rolling?'ra-memory':'ra-output',rolling?['Memory tokens', compact?'final embeddings':'final-layer embeddings']:['Final output']);
    if(id==='shared') {
      s+=box(c.px,centers[1]-c.ph/2,c.pw,c.ph,'ra-projection',['Shared KV','projection']);
      s+=label(c.px+c.pw/2,compact?290:223,['Same KV','at every layer'],'ra-small');
    } else centers.forEach((y,i)=>{
      s+=box(c.px,y-c.ph/2,c.pw,c.ph,rolling?'ra-projection':'ra-cache',rolling?[`KV projection ${i+1}`]:compact?[`Layer ${i+1}`,'KV cache']:[`Layer ${i+1} KV cache`]);
    });
    s+=label(past,c.input+14,['Input tokens'],'ra-small')+label(next,c.input+14,['Input tokens'],'ra-small');
    if(!compact)s+=label(552,centers[0]-7,['KV'],'ra-small');
    s+='</svg>';
    return s;
  }
  function init() {
    const root=document.getElementById('architecture-diagram');
    if(!root||root.dataset.raReady)return;
    root.dataset.raReady='true';root.classList.add('ra-diagram');
    const media=window.matchMedia('(max-width: 600px)');
    function render(){
      root.innerHTML=`<div class="ra-legend"><span><i class="ra-memory-key"></i>Memory tokens</span><span><i class="ra-cache-key"></i>KV cache</span><span><i class="ra-projection-key"></i>KV projection</span><span><i class="ra-arrow-key"></i>Historical read path</span></div>${families.map(f=>`<figure class="ra-card ra-card-${f.id}"><h4>${f.title}</h4>${draw(f,media.matches)}<figcaption>${f.note}</figcaption></figure>`).join('')}<p class="ra-note">Three global layers are illustrated. Framewise attention and the current chunk’s queries are omitted. In the rolling variants, numbered projection boxes have separate weights; the shared projection is applied once.</p>`;
    }
    media.addEventListener('change',render);render();
  }
  function initStorage() {
    const root=document.getElementById('storage-diagram');
    if(!root||root.dataset.raReady)return;
    root.dataset.raReady='true';root.classList.add('ra-diagram','ra-storage');
    root.innerHTML=`<div class="ra-storage-key"><span><i></i><strong>Strong outlines:</strong> keep between chunks</span><span>Faded elements show computation.</span></div><div class="ra-storage-grid">${families.slice(0,2).map(f=>`<figure class="ra-card ra-card-${f.id}"><h4>${f.title}</h4>${draw(f,true,true)}<figcaption>${f.id==='block'?'<strong>Keep all per-layer KV caches.</strong><span>Each layer’s computed KV is needed by later chunks.</span>':'<strong>Keep only memory tokens.</strong><span>Layer-specific KV is recoverable; caching it for speed is optional.</span>'}</figcaption></figure>`).join('')}</div><p class="ra-note">Highlighted storage is the required attention history; model weights and temporary workspace are excluded.</p>`;
  }
  function initAll(){init();initStorage();}
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',initAll);else initAll();
})();
