(() => {
  'use strict';
  const assetBase = (() => { try { const s = document.currentScript && document.currentScript.src; return s && !s.startsWith('blob:') ? new URL('.', s) : null; } catch { return null; } })();
  const D = window.rollingTrajectoryData;
  if (!D || !D.trajectories.length) return;
  const memoryColors = ['#4e91b6', '#e0a35f', '#77a98b', '#d8dfe3'];
  const timeColors = ['#b6bfc6', '#61b7b2', '#d9b448', '#5388ba', '#a58ab8', '#d94d50', '#75a587'];
  const fmt = (v, digits = 2) => Number(v).toFixed(digits);
  const esc = value => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
  const signed = value => `${value > 0 ? '+' : ''}${fmt(value, 1)}%`;
  const finite = value => typeof value === 'number' && Number.isFinite(value);
  const svg = (w, h, body, label) => `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(label)}">${body}</svg>`;
  const line = (points, x, y) => points.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(2)},${y(v).toFixed(2)}`).join(' ');
  const area = (lo, hi, x, y) => line(hi, x, y) + lo.map((v, j) => {const i = lo.length - 1 - j; return `L${x(i).toFixed(2)},${y(lo[i]).toFixed(2)}`;}).join(' ') + 'Z';
  const legend = items => `<div class="sq-legend">${items.map(([label, color, cls = '']) => `<span><i class="${cls}" style="--sq-color:${color}"></i>${esc(label)}</span>`).join('')}</div>`;
  const plotWidth = root => Math.max(280, root.clientWidth - parseFloat(getComputedStyle(root).paddingLeft) - parseFloat(getComputedStyle(root).paddingRight));
  function trajectoryOptions(selected) {
    return [...new Set(D.trajectories.map(t => t.dataset))].map(dataset => `<optgroup label="${esc(dataset)}">${D.trajectories.filter(t => t.dataset === dataset).map(t => `<option value="${esc(t.id)}" ${t.id === selected ? 'selected' : ''}>${esc(t.label)} · ${t.input_views.toLocaleString()} views</option>`).join('')}</optgroup>`).join('');
  }
  const trajectory = id => D.trajectories.find(t => t.id === id);
  const defaultTrajectory = (dataset, name) => D.trajectories.find(t => t.dataset === dataset && t.sequence === name) || D.trajectories[0];
  const nearestBudget = (runs, wanted) => runs.reduce((best, r) => Math.abs(r.percent - wanted) < Math.abs(best.percent - wanted) ? r : best, runs[0]).percent;
  function budgetOptions(runs, selected) {
    return runs.map(r => `<option value="${r.percent}" ${r.percent === selected ? 'selected' : ''}>${r.percent}% · ${fmt(r.cache_gib)} GiB${r.direct_resident ? ' · full cache' : ''}</option>`).join('');
  }
  function niceStep(value) {
    if (!(value > 0)) return 1;
    const power = 10 ** Math.floor(Math.log10(value));
    return ([1, 2, 2.5, 5, 10].find(f => f * power >= value) || 10) * power;
  }
  function zeroScale(maximum) {
    const step = niceStep(Math.max(maximum, 1e-6) * 1.06 / 3);
    const max = Math.ceil(maximum * 1.06 / step) * step || step;
    return {max, ticks: Array.from({length: Math.round(max / step) + 1}, (_, i) => i * step)};
  }
  const tickLabel = v => v === 0 ? '0' : v >= 100 ? fmt(v, 0) : v >= 1 ? String(Number(fmt(v, 2))) : String(Number(v.toPrecision(3)));
  function frame(w, h, scale, views, chunk, xlabels = false) {
    const l = 48, r = 10, top = 9, bottom = xlabels ? 35 : 12;
    const x = v => l + v / views * (w-l-r), y = v => top + (1-v/scale.max)*(h-top-bottom);
    let marks = scale.ticks.map(t => `<line x1="${l}" x2="${w-r}" y1="${y(t)}" y2="${y(t)}" stroke="#e1e7eb"/><text x="${l-7}" y="${y(t)+4}" text-anchor="end" font-size="11" fill="#526776">${tickLabel(t)}</text>`).join('');
    [...new Set([0, Math.floor(views / 2 / chunk) * chunk, views])].forEach(t => {
      marks += `<line x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${h-bottom}" stroke="#eef1f3"/>`;
      if (xlabels) marks += `<text x="${x(t)}" y="${h-16}" text-anchor="${t === 0 ? 'start' : t === views ? 'end' : 'middle'}" font-size="11" fill="#526776">${t.toLocaleString()}</text>`;
    });
    return {x, y, marks, top, end:h-bottom};
  }
  const loading = new Map();
  function loadRecords(t) {
    if (window.rollingTrajectoryRecords?.[t.id]) return Promise.resolve(window.rollingTrajectoryRecords[t.id]);
    if (loading.has(t.id)) return loading.get(t.id);
    const promise = new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = new URL(t.record_script, assetBase).href;
      script.onload = () => window.rollingTrajectoryRecords?.[t.id] ? resolve(window.rollingTrajectoryRecords[t.id]) : reject(new Error('The trajectory records are missing.'));
      script.onerror = () => reject(new Error('The local trajectory asset could not be loaded.'));
      document.head.appendChild(script);
    }).catch(error => {loading.delete(t.id); throw error;});
    loading.set(t.id, promise);
    return promise;
  }
  function sequence(root) {
    root.classList.add('sq-example');
    let t = defaultTrajectory('EuRoC', 'MH_01_easy'), budget = 20, current = 0, width = 0, generation = 0;
    let data = null, rows = [], frames = [], scales = null;
    root.innerHTML = `<div class="sq-controls sq-trajectory-controls"><label for="sq-trajectory">Trajectory</label><select id="sq-trajectory">${trajectoryOptions(t.id)}</select></div>
      <div class="sq-controls"><label for="sq-budget">Projected-KV cache</label><select id="sq-budget"></select><output id="sq-sequence-summary"></output></div>
      <p class="sq-status" role="status" aria-live="polite"></p><button type="button" class="sq-retry" hidden>Retry loading this trajectory</button>
      <div class="sq-plots">
      <div class="sq-chart"><h4 class="sq-title">1. Allocated memory and cache fill <span>(GiB)</span></h4>${legend([['KV cache',memoryColors[0]],['Memory tokens',memoryColors[1]],['Block means',memoryColors[2]],['Other allocated',memoryColors[3]],['Allocated, unfilled','', 'sq-hatch'],['Step peak','', 'sq-line']])}<div data-sq="memory"></div><p class="sq-readout" data-sq="memory-value"></p></div>
      <div class="sq-chart"><h4 class="sq-title">2. Avoidable reprojections / raw requests <span>(%)</span></h4><div data-sq="miss"></div><p class="sq-readout" data-sq="miss-value"></p><p class="sq-interpretation" data-sq="reuse-explanation"></p></div>
      <div class="sq-chart"><h4 class="sq-title" data-sq="time-title"></h4>${legend(D.components.map((label,i)=>[label,timeColors[i]]).concat([['Chunk time (timing pass)','','sq-line sq-dash']]))}<div data-sq="time"></div><p class="sq-readout" data-sq="time-value"></p><p class="sq-interpretation" data-sq="time-explanation"></p></div>
      <div class="sq-cursor-controls"><label for="sq-view">Processed views</label><input id="sq-view" type="range" min="0" max="0" step="1" value="0"><output id="sq-view-label"></output></div><p class="sq-note" data-sq="sequence-note"></p></div>`;
    const budgetSelect = root.querySelector('#sq-budget'), slider = root.querySelector('#sq-view');
    function intro() {
      const r = t.runs.find(r => r.percent === budget), target = document.getElementById('sequence-intro');
      if (!r || !target) return;
      target.innerHTML = `<strong>${esc(t.label)}: ${t.input_views.toLocaleString()} views with ${r.direct_resident ? 'the full cache' : `a ${budget}% cache`}.</strong> The projected keys and values of all eight layers would take ${fmt(t.full_kv_gib)} GiB; this run uses ${fmt(r.cache_gib)} GiB of cache and peaks at ${fmt(r.peak_gib)} GiB of GPU memory.`;
    }
    function updateCursor() {
      if (!rows.length) return;
      const row = rows[current];
      root.querySelectorAll('.sq-cursor').forEach((el, i) => {el.setAttribute('x1', frames[i].x(row.views)); el.setAttribute('x2', frames[i].x(row.views));});
      slider.value = String(current);
      root.querySelector('#sq-view-label').textContent = row.views.toLocaleString();
      root.querySelector('[data-sq=memory-value]').textContent = `Cache filled ${fmt(row.live_gib[0])} / ${fmt(row.capacity_gib[0])} GiB · memory tokens ${fmt(row.live_gib[1])} GiB · means ${fmt(row.live_gib[2])} GiB · step peak ${fmt(row.peak_gib)} GiB`;
      root.querySelector('[data-sq=miss-value]').textContent = finite(row.miss_pct) ? `${fmt(row.miss_pct,4)}% · ${row.avoidable_projections.toLocaleString()} avoidable projections / ${row.raw_requests.toLocaleString()} raw requests` : 'Cache-miss counters were not recorded for this control.';
      root.querySelector('[data-sq=time-value]').textContent = `Chunk time ${fmt(row.clean_s,3)} s (timing pass) · historical KV projection ${fmt(row.component_s[5],3)} s (profiling pass)`;
    }
    function render() {
      width = root.clientWidth;
      if (!data) return;
      const run = t.runs.find(r => r.percent === budget), recorded = data.runs.find(r => r.percent === budget);
      rows = recorded?.records || [];
      if (!rows.length) {root.querySelector('.sq-status').textContent='Per-step measurements are not available for this budget.';root.querySelector('.sq-plots').hidden=true;return;}
      root.querySelector('.sq-plots').hidden=false;
      root.querySelector('.sq-status').textContent='';
      current = Math.min(current, rows.length - 1);
      slider.max = String(rows.length - 1); slider.disabled = false;
      const w = plotWidth(root), views = t.plotted_views, chunk = t.chunk_views, cursor = f => `<line class="sq-cursor" x1="0" x2="0" y1="${f.top}" y2="${f.end}" stroke="#8a3844" stroke-width="1" stroke-dasharray="2 3"/>`;
      const mem = frame(w,155,scales.memory,views,chunk), xp = i => mem.x(rows[i].views);
      let body = mem.marks + '<defs><pattern id="sq-unfilled" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(40)"><rect width="6" height="6" fill="#f9fbfc"/><line x1="0" y1="0" x2="0" y2="6" stroke="#aebbc3" stroke-width="1.5"/></pattern></defs>';
      let base = rows.map(() => 0);
      for (let k=0;k<3;k++) {
        const live=rows.map((r,i)=>base[i]+r.live_gib[k]), cap=rows.map((r,i)=>base[i]+r.capacity_gib[k]);
        body+=`<path d="${area(base,cap,xp,mem.y)}" fill="url(#sq-unfilled)"/><path d="${area(base,live,xp,mem.y)}" fill="${memoryColors[k]}"/>`;base=cap;
      }
      const allocated=rows.map((r,i)=>base[i]+r.other_gib);
      body+=`<path d="${area(base,allocated,xp,mem.y)}" fill="${memoryColors[3]}"/><path d="${line(rows.map(r=>r.peak_gib),xp,mem.y)}" fill="none" stroke="#243441" stroke-width="1.7"/>`+cursor(mem);
      root.querySelector('[data-sq=memory]').innerHTML=svg(w,155,body,`${t.label}: allocated memory, filled memory token and KV payload, and peak GPU allocation`);
      const miss=frame(w,105,scales.miss,views,chunk);
      body=miss.marks+`<path d="${line(rows.map(r=>r.miss_pct ?? 0),i=>miss.x(rows[i].views),miss.y)}" fill="none" stroke="#c5363d" stroke-width="2.2"/>`+cursor(miss);
      root.querySelector('[data-sq=miss]').innerHTML=svg(w,105,body,`${t.label}: avoidable historical reprojections divided by raw requests`);
      const tm=frame(w,182,scales.time,views,chunk,true);base=rows.map(()=>0);body=tm.marks;
      for(let k=0;k<D.components.length;k++){const hi=rows.map((r,i)=>base[i]+r.component_s[k]);body+=`<path d="${area(base,hi,i=>tm.x(rows[i].views),tm.y)}" fill="${timeColors[k]}"/>`;base=hi;}
      body+=`<path d="${line(rows.map(r=>r.clean_s),i=>tm.x(rows[i].views),tm.y)}" fill="none" stroke="#20313d" stroke-width="1.4" stroke-dasharray="4 3"/>`+cursor(tm);
      root.querySelector('[data-sq=time]').innerHTML=svg(w,182,body,`${t.label}: exclusive profiled component times and chunk time from the timing pass`);
      frames=[mem,miss,tm];
      root.querySelector('[data-sq=time-title]').innerHTML=`3. Time per ${chunk}-view chunk <span>(seconds)</span>`;
      root.querySelector('#sq-sequence-summary').textContent=`Mean ${fmt(run.mean_step_s,3)} s/chunk`;
      const totalRaw=rows.reduce((sum,r)=>sum+(r.raw_requests || 0),0), totalAvoidable=rows.reduce((sum,r)=>sum+(r.avoidable_projections || 0),0);
      const totalProjection=rows.reduce((sum,r)=>sum+r.component_s[5],0), totalProfile=rows.reduce((sum,r)=>sum+r.profile_s,0);
      root.querySelector('[data-sq=reuse-explanation]').innerHTML=run.direct_resident ? '<strong>1–2. The full cache keeps all past keys and values.</strong> No entries are evicted, so avoidable cache-miss reprojection is zero.' : `<strong>1–2. Overlapping requests reuse a bounded cache.</strong> At ${budget}% capacity, avoidable reprojections account for ${fmt(100*totalAvoidable/totalRaw,4)}% of raw requests over this sequence. The denominator retains repeated requests before deduplication.`;
      root.querySelector('[data-sq=time-explanation]').innerHTML=`<strong>3. <span class="sq-projection-text" style="color:${timeColors[5]}">KV reprojection</span> takes ${fmt(100*totalProjection/totalProfile,1)}% of profiled memory-transformer time.</strong> The red band averages ${fmt(1000*totalProjection/rows.length,0)} ms/chunk${run.direct_resident ? '; the fully resident control has no historical miss reprojection.' : ', including first-time projections as well as avoidable cache-miss work.'}`;
      root.querySelector('[data-sq=sequence-note]').textContent=`${rows.length} complete chunks (${views.toLocaleString()} timed views) from ${t.input_views.toLocaleString()} input views. Solid memory bands show filled payload; hatching shows allocated capacity still unfilled. The peak line includes temporary tensors. Misses exclude first-ever requests; raw requests remain before deduplication. Timing stacks come from a separate profiling pass. Axes are shared across this trajectory’s measured budgets.`;
      intro(); updateCursor();
      root.dataset.trajectory=t.id;root.dataset.budget=String(budget);root.dataset.loading='false';
    }
    async function changeTrajectory() {
      const token=++generation;
      t=trajectory(root.querySelector('#sq-trajectory').value);
      const supported=t.runs.filter(r=>r.has_records);
      budget=nearestBudget(supported.length?supported:t.runs,budget);
      budgetSelect.innerHTML=budgetOptions(supported.length?supported:t.runs,budget);
      budgetSelect.disabled=true;slider.disabled=true;data=null;rows=[];
      root.dataset.loading='true';root.querySelector('.sq-plots').hidden=true;
      root.querySelector('.sq-retry').hidden=true;root.querySelector('.sq-status').textContent=`Loading ${t.label} measurements…`;
      root.querySelector('#sq-sequence-summary').textContent='';intro();
      const requested=t;
      try {
        const loaded=await loadRecords(requested);
        if(token!==generation)return;
        data=loaded;const records=data.runs.flatMap(r=>r.records);
        scales={memory:zeroScale(Math.max(...records.map(r=>Math.max(r.peak_gib,r.capacity_gib.reduce((a,b)=>a+b,0)+r.other_gib)))),miss:zeroScale(Math.max(.001,...records.map(r=>r.miss_pct || 0))),time:zeroScale(Math.max(...records.map(r=>Math.max(r.clean_s,r.profile_s,r.component_s.reduce((a,b)=>a+b,0)))))};
        current=(data.runs.find(r=>r.percent===budget)?.records.length || 1)-1;
        budgetSelect.disabled=false;render();
      } catch(error) {
        if(token!==generation)return;
        root.dataset.loading='false';root.querySelector('.sq-status').textContent=`${requested.label}: ${error.message} Select another trajectory or retry.`;root.querySelector('.sq-retry').hidden=false;
      }
    }
    root.querySelector('#sq-trajectory').addEventListener('change',changeTrajectory);
    root.querySelector('.sq-retry').addEventListener('click',changeTrajectory);
    budgetSelect.addEventListener('change',e=>{budget=Number(e.target.value);render();});
    slider.addEventListener('input',e=>{current=Number(e.target.value);updateCursor();});
    root.addEventListener('pointermove',event=>{
      const chart=event.target.closest('.sq-chart svg');if(!chart||event.pointerType==='touch'||!rows.length)return;
      const bounds=chart.getBoundingClientRect(),w=chart.viewBox.baseVal.width;
      const target=Math.max(0,Math.min(t.plotted_views,((event.clientX-bounds.left)/bounds.width*w-48)/(w-58)*t.plotted_views));
      let lo=0,hi=rows.length-1;while(lo<hi){const mid=(lo+hi)>>1;if(rows[mid].views<target)lo=mid+1;else hi=mid;}
      const index=lo>0&&Math.abs(rows[lo-1].views-target)<Math.abs(rows[lo].views-target)?lo-1:lo;
      if(index!==current){current=index;updateCursor();}
    });
    new ResizeObserver(()=>{if(Math.abs(root.clientWidth-width)>1)render();}).observe(root);
    changeTrajectory();
  }
  function tradeoff(root) {
    root.classList.add('sq-tradeoff');
    let t=defaultTrajectory('KITTI','09'),selected=20,width=0;
    root.innerHTML=`<div class="sq-controls sq-trajectory-controls"><label for="sq-trade-trajectory">Trajectory</label><select id="sq-trade-trajectory">${trajectoryOptions(t.id)}</select></div><div class="sq-controls"><label for="sq-trade-budget">Inspect cache budget</label><select id="sq-trade-budget"></select><span>Timing-pass means</span></div><div data-sq="trade-chart"></div><div class="sq-stats" aria-live="polite"></div><p class="sq-note" data-sq="trade-note"></p>`;
    function render() {
      const w=plotWidth(root),h=264,l=45,r=20,top=25,bottom=66;width=root.clientWidth;
      const full=t.runs.find(q=>q.direct_resident&&q.percent===100),reference=full||t.runs[t.runs.length-1];
      const first=t.runs[0].percent,last=t.runs[t.runs.length-1].percent;
      const minimum=Math.min(...t.runs.map(q=>q.mean_step_s)),maximum=Math.max(...t.runs.map(q=>q.mean_step_s));
      const step=niceStep(Math.max(maximum-minimum,maximum*.08)/4),low=Math.max(0,Math.floor((minimum-step*.25)/step)*step),high=Math.ceil((maximum+step*.25)/step)*step;
      const x=p=>l+(p-first)/Math.max(1,last-first)*(w-l-r),y=s=>top+(high-s)/(high-low)*(h-top-bottom);
      const ticks=Array.from({length:Math.round((high-low)/step)+1},(_,i)=>low+i*step);
      let body=ticks.map(v=>`<line x1="${l}" x2="${w-r}" y1="${y(v)}" y2="${y(v)}" stroke="#e1e7eb"/><text x="${l-8}" y="${y(v)+4}" font-size="11" text-anchor="end" fill="#526776">${tickLabel(v)}</text>`).join('');
      body+=`<text x="${l}" y="12" font-size="11" fill="#526776">Seconds / chunk</text><text x="${l}" y="${h-8}" font-size="11" fill="#526776">Projected-KV capacity: % of full KV / GiB</text>`;
      body+=`<line x1="${l}" x2="${w-r}" y1="${y(reference.mean_step_s)}" y2="${y(reference.mean_step_s)}" stroke="#536778" stroke-dasharray="4 4"/><text x="${w-r-7}" y="${y(reference.mean_step_s)+15}" font-size="11" text-anchor="end" fill="#526776">${reference.percent}% ${full?'full-cache':'cache'} reference</text>`;
      body+=`<path d="${t.runs.map((q,i)=>`${i?'L':'M'}${x(q.percent)},${y(q.mean_step_s)}`).join(' ')}" fill="none" stroke="#347a9f" stroke-width="2.3"/>`;
      const labelled=[];t.runs.forEach((q,i)=>{if(i===0||i===t.runs.length-1||(x(q.percent)-x(labelled[labelled.length-1])>=42&&x(last)-x(q.percent)>=42)||w>=650)labelled.push(q.percent);});
      t.runs.forEach(q=>{
        if(labelled.includes(q.percent))body+=`<text x="${x(q.percent)}" y="${h-bottom+20}" font-size="12" text-anchor="middle" fill="#20313d">${q.percent}%</text><text x="${x(q.percent)}" y="${h-bottom+36}" font-size="11" text-anchor="middle" fill="#526776">${fmt(q.cache_gib,1)}</text>`;
        body+=`<circle class="sq-point" data-budget="${q.percent}" cx="${x(q.percent)}" cy="${y(q.mean_step_s)}" r="${q.percent===selected?6:4}" fill="${q.percent===selected?'#c16b36':q.direct_resident?'#20313d':'#347a9f'}" tabindex="0" role="button" aria-label="${q.percent}% cache, ${fmt(q.cache_gib)} GiB, ${fmt(q.mean_step_s,3)} seconds"><title>${q.percent}%: ${fmt(q.mean_step_s,3)} s/chunk</title></circle>`;
      });
      root.querySelector('[data-sq=trade-chart]').innerHTML=svg(w,h,body,`${t.label}: measured mean chunk time versus projected KV capacity`);
      const q=t.runs.find(q=>q.percent===selected),overhead=100*(q.mean_step_s/reference.mean_step_s-1);
      root.querySelector('.sq-stats').innerHTML=`<div>Projected cache<strong>${fmt(q.cache_gib)} GiB</strong>${q.percent}% of full KV</div><div>Total peak GPU<strong>${fmt(q.peak_gib)} GiB</strong>includes other tensors</div><div>Mean chunk time<strong>${fmt(q.mean_step_s,3)} s</strong>${q.percent===reference.percent?`${reference.percent}% ${full?'full-cache':'cache'} reference`:`${signed(overhead)} vs ${reference.percent}% cache`}</div>`;
      root.querySelector('[data-sq=trade-note]').textContent=`${t.plotted_views/t.chunk_views} complete ${t.chunk_views}-view chunks (${t.plotted_views.toLocaleString()} timed views) from ${t.input_views.toLocaleString()} input views. Budgets are relative to full-sequence KV. ${full?'The dashed line marks the full cache.':'The full cache does not fit; the dashed line and relative times use the largest fitting tested budget, '+reference.percent+'%, not a 100% timing.'} Each point is a separate timing run.`;
      const intro=document.getElementById('tradeoff-intro');
      if(intro)intro.innerHTML=`<strong>${esc(t.label)}: a ${q.percent}% cache runs at ${fmt(q.mean_step_s,3)} seconds per ${t.chunk_views}-view chunk.</strong> The cache holds ${fmt(q.cache_gib)} GiB of projected keys and values instead of ${fmt(t.full_kv_gib)} GiB. ${full?`${q.percent===100?'This is the full cache.':`Mean time is ${signed(overhead)} relative to the full cache.`}`:`The bounded cache fits this sequence, whereas the full cache exceeds GPU memory. Times are absolute.`}`;
      root.dataset.trajectory=t.id;root.dataset.budget=String(selected);
      root.querySelectorAll('[data-budget]').forEach(point=>{
        const choose=()=>{selected=Number(point.dataset.budget);root.querySelector('#sq-trade-budget').value=String(selected);render();root.querySelector(`[data-budget="${selected}"]`).focus({preventScroll:true});};
        point.addEventListener('click',choose);point.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose();}});
      });
    }
    function changeTrajectory(){t=trajectory(root.querySelector('#sq-trade-trajectory').value);selected=nearestBudget(t.runs,selected);root.querySelector('#sq-trade-budget').innerHTML=budgetOptions(t.runs,selected);render();}
    root.querySelector('#sq-trade-trajectory').addEventListener('change',changeTrajectory);
    root.querySelector('#sq-trade-budget').addEventListener('change',e=>{selected=Number(e.target.value);render();});
    new ResizeObserver(()=>{if(Math.abs(root.clientWidth-width)>1)render();}).observe(root);
    changeTrajectory();
  }
  function init(){const a=document.getElementById('sequence-example'),b=document.getElementById('cache-tradeoff');if(a&&!a.dataset.initialized){a.dataset.initialized='true';sequence(a);}if(b&&!b.dataset.initialized){b.dataset.initialized='true';tradeoff(b);}}
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
})();
