(() => {
 const root=document.getElementById('rolling-causal-comparison');
 function representativeArms(mode){
  const score=arm=>{const rows=window.rollingResults.filter(r=>r.arm===arm&&r.mode===mode);return rows.reduce((sum,r)=>sum+Number(r.pose_auc_5),0)/rows.length;};
  const block=['block-causal LR1','block-causal LR2'].sort((a,b)=>score(b)-score(a))[0];
  return [[block,'Block causal'],['1-cache + rotation','Shared KV'],['8-cache warm init','Layer-specific KV']];
 }
 const views=[2,4,8,16,32,50,64,128];
 const get=id=>document.getElementById(id);
 function shade(lower){
  const rows=[...get('rc-results').tBodies[0].rows];
  for(let col=1;col<=9;col++){
   const ranked=rows.map(row=>({cell:row.cells[col],value:Number(row.cells[col].dataset.rankValue)})).sort((a,b)=>lower?a.value-b.value:b.value-a.value);
   let rank=0;
   ranked.forEach((item,i)=>{if(i===0||ranked[i-1].value!==item.value)rank=i;if(rank===0)item.cell.classList.add('ma-rank-best');const scaled=4*rank/(ranked.length-1),base=Math.floor(scaled),fraction=scaled-base;const level=fraction===.5?(base%2===0?base:base+1):Math.round(scaled);if(level!==2)item.cell.classList.add('ma-rank-'+level);});
  }
 }
 function render(){
  const mode=get('rc-mode').value,dataset=get('rc-dataset').value,metric=get('rc-metric').value;
  const arms=representativeArms(mode);
  get('rc-selected-configurations').innerHTML=`<li><strong>Block causal:</strong> ${arms[0][0].endsWith('LR2')?'2×':'1×'} learning rate in this mode.</li><li><strong>Shared KV:</strong> head rotation, 2× learning rate.</li><li><strong>Layer-specific KV:</strong> warm-initialized exporters, 1× learning rate.</li>`;
  const mean=a=>a.reduce((s,x)=>s+Number(x),0)/a.length;
  const cell=(raw,derived=false)=>{const display=Number(raw).toFixed(metric==='pose_ate_rmse'?6:2);return `<td data-rank-value="${raw}" tabindex="0" title="${derived?'Computed mean: ':''}${raw}" data-value="${raw}">${display}</td>`;};
  get('rc-results').innerHTML=`<caption>Table R1. ${get('rc-metric').selectedOptions[0].textContent} · ${get('rc-mode').selectedOptions[0].textContent} · ${get('rc-dataset').selectedOptions[0].textContent}</caption><thead><tr><th scope="col" rowspan="2">Variant</th><th scope="colgroup" colspan="8">Number of input views</th><th scope="col" rowspan="2">Mean<br>(2–128)</th></tr><tr>${views.map(v=>`<th scope="col">${v}</th>`).join('')}</tr></thead><tbody>`+arms.map(([key,label])=>{
   const values=views.map(view=>{const rows=window.rollingResults.filter(r=>r.arm===key&&r.mode===mode&&Number(r.views)===view&&(dataset==='mean'||r.dataset===dataset));return dataset==='mean'?mean(rows.map(r=>r[metric])):rows[0][metric];});
   return `<tr data-source-arm="${key}"><th scope="row">${label}</th>${values.map(v=>cell(v,dataset==='mean')).join('')}${cell(mean(values),true)}</tr>`;
  }).join('')+'</tbody>';
  shade(metric==='pose_ate_rmse');
 }
 ['rc-mode','rc-dataset','rc-metric'].forEach(id=>get(id).addEventListener('change',render));render();
})();
