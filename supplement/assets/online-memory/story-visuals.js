(() => {
  'use strict';

  const designs = {
    block: {
      name: 'Block causal',
      source: 'Stored K/V from each layer',
      operations: ['Read layer 1 K/V', 'Read layer 2 K/V', 'Read layer 3 K/V'],
      required: 'Keep each layer’s historical keys and values.',
      optional: 'Memory tokens do not directly supply these intermediate K/V.',
      steps: [
        'Each current layer reads the keys and values saved by that same layer for earlier chunks.',
        'As this chunk passes through the layers, each layer produces the K/V needed by the next chunk.',
        'Keep the new K/V from every layer alongside the earlier history.'
      ]
    },
    layer: {
      name: 'Rolling · layer-specific KV',
      source: 'Stored memory tokens',
      operations: ['Layer 1 projection', 'Layer 2 projection', 'Layer 3 projection'],
      required: 'Keep one bank of memory tokens.',
      optional: 'Layer-specific K/V can be reconstructed or cached for speed.',
      steps: [
        'Every current layer reads the same memory tokens through its own K/V projection.',
        'Finish all layers of this chunk before its memory tokens become available to the next chunk.',
        'Append this chunk’s memory tokens. Retaining their projected K/V is optional.'
      ]
    },
    shared: {
      name: 'Rolling · shared KV',
      source: 'Stored memory tokens',
      operations: ['One shared projection'],
      required: 'Keep one bank of memory tokens.',
      optional: 'Shared K/V can be reconstructed or cached for speed.',
      steps: [
        'Project earlier memory tokens once. Every current layer reads the same historical K/V.',
        'Finish all layers of this chunk before its memory tokens become available to the next chunk.',
        'Append this chunk’s memory tokens. One shared projection recovers its historical K/V.'
      ]
    }
  };

  function stepButtons(names, selected) {
    return `<div class="rs-v-steps" role="group" aria-label="Explanation steps">${names.map((name, i) =>
      `<button type="button" data-step="${i}" aria-pressed="${i === selected}"><span>${i + 1}</span> ${name}</button>`
    ).join('')}</div>`;
  }

  function preserveFocus(root, render) {
    const active = document.activeElement;
    const selector = root.contains(active) && active.matches('button[data-design], button[data-step]')
      ? (active.hasAttribute('data-design') ? `[data-design="${active.dataset.design}"]` : `[data-step="${active.dataset.step}"]`)
      : null;
    render();
    if (selector) root.querySelector(selector)?.focus({preventScroll: true});
  }

  function history(root) {
    let design = 'layer', step = 0;
    function render() {
      preserveFocus(root, () => {
        const d = designs[design];
        root.dataset.design = design;
        root.dataset.step = String(step);
        const bank = design === 'block'
          ? [1, 2, 3].map(layer => `<span class="rs-v-bank-row">Layer ${layer}: K + V</span>`).join('')
          : '<span class="rs-v-embedding">Memory tokens<br><small>one retained copy</small></span>';
        root.innerHTML = `
          <div class="rs-v-designs" role="group" aria-label="Memory design">${Object.entries(designs).map(([key, item]) =>
            `<button type="button" data-design="${key}" aria-pressed="${key === design}">${item.name}</button>`
          ).join('')}</div>
          ${stepButtons(['Read history', 'Finish chunk', 'Keep state'], step)}
          <div class="rs-v-history" role="group" aria-label="How the current chunk reads history; three illustrative global layers">
            <div class="rs-v-bank ${step === 2 ? 'rs-v-active' : ''}">
              <div class="rs-v-label">${step === 2 ? "History for next chunk" : "Earlier chunks"}</div>
              <strong>${d.source}</strong>
              <div class="rs-v-bank-content">${bank}</div>${step === 2 ? '<div class="rs-v-appended">Earlier + current chunk</div>' : ""}
            </div>
            <div class="rs-v-projections ${step === 0 ? 'rs-v-active' : ''}">
              <div class="rs-v-label">Historical K/V for attention</div>
              <div class="rs-v-projector-list ${design === 'shared' ? 'rs-v-shared' : ''}">${d.operations.map(operation =>
                `<span class="rs-v-projector"><span aria-hidden="true">→</span> ${operation} <span aria-hidden="true">→</span></span>`
              ).join('')}</div>
              ${design === 'shared' ? '<small>Same K/V at all three layers</small>' : ''}
            </div>
            <div class="rs-v-current ${step === 1 ? 'rs-v-active' : ''}">
              <div class="rs-v-label">Current chunk</div>
              ${[1, 2, 3].map(layer => `<span class="rs-v-layer">Global layer ${layer}</span>`).join('')}
              <span class="rs-v-final ${step > 0 ? 'rs-v-final-ready' : ''}">${step > 0 ? 'Memory tokens ready' : 'Finish all layers ↓'}</span>
            </div>
          </div>
          <p class="rs-v-explanation" aria-live="polite"><strong>${['Read history.', 'Finish the current chunk.', 'Between chunks.'][step]}</strong> ${d.steps[step]}</p>
          <div class="rs-v-retained ${step === 2 ? 'rs-v-active' : ''}"><strong>Required history:</strong> ${d.required} <span>${d.optional}</span></div>
          `;
      });
    }
    root.addEventListener('click', event => {
      const button = event.target.closest('button');
      if (!button || !root.contains(button)) return;
      if (button.dataset.design && designs[button.dataset.design]) design = button.dataset.design;
      else if (button.hasAttribute('data-step')) step = Number(button.dataset.step);
      else return;
      render();
    });
    render();
  }

  function cache(root) {
    let step = 0;
    root.classList.add('rs-v-cache-guide');
    const queries = [[2, 3], [3, 5], [5, 6]];
    const tile = (number, type = '') => `<span class="rs-v-tile ${type ? `rs-v-${type}` : ''}" aria-label="Group ${number}${type === 'hit' ? ', read from KV cache' : type === 'miss' ? ', reprojected from memory tokens' : ''}">${number}</span>`;
    const explanations = [
      '<strong>Select before projecting.</strong> Queries score the retained block means. Here, six requests reduce to four distinct historical groups; unselected groups need no KV projection for this read.',
      '<strong>Read through the cache.</strong> Read groups 2 and 3 from the KV cache. For missing groups 5 and 6, gather their memory tokens and project the required K/V.',
      '<strong>Attend.</strong> Cached and reconstructed K/V join the same attention read. A cache miss adds projection work; it does not remove the requested history.'
    ];
    function render() {
      preserveFocus(root, () => {
        root.dataset.step = String(step);
        root.innerHTML = `
          ${stepButtons(['Select', 'Read through cache', 'Attend'], step)}
          <div class="rs-v-memory-inventory" role="group" aria-label="Memory retained across chunks">
            <div class="rs-v-inventory-heading">Retained across chunks</div>
            <div class="rs-v-resident rs-v-embedding-bank">
              <strong>Memory token bank</strong>
              <span>All historical tokens; source for reconstructing K/V</span>
            </div>
            <div class="rs-v-resident rs-v-mean-bank ${step === 0 ? 'rs-v-active' : ''}">
              <strong>Block means</strong>
              <span>Small key representatives used to select groups</span>
            </div>
          </div>
          <div class="rs-v-selection ${step === 0 ? 'rs-v-active' : ''}">
            <strong>Queries score block means <span aria-hidden="true">→</span> select historical groups</strong>
            <div class="rs-v-query-list">${queries.map((ids, i) => `<div class="rs-v-query"><span>Query ${i + 1}</span>${ids.map(n => tile(n)).join('')}</div>`).join('')}</div>
            <div class="rs-v-selected"><span>Combine repeated requests <span aria-hidden="true">→</span></span><div class="rs-v-tiles">${[2, 3, 5, 6].map(n => tile(n)).join('')}</div></div>
          </div>
          <div class="rs-v-readthrough ${step === 1 ? 'rs-v-active' : ''}" role="group" aria-label="Read selected historical KV through a bounded KV cache">
            <div class="rs-v-readthrough-heading"><strong>Look up selected K/V in the KV cache</strong><span>Bounded storage for projected K/V</span></div>
            <div class="rs-v-read-branches">
              <div class="rs-v-read-hit">
                <div class="rs-v-branch-title">Cache hit <span class="rs-v-tiles">${[2, 3].map(n => tile(n, 'hit')).join('')}</span></div>
                <div class="rs-v-cache-before"><span>Already cached:</span><span class="rs-v-tiles">${[1, 2, 3, 4].map(n => tile(n, n === 2 || n === 3 ? 'hit' : '')).join('')}</span></div>
                <p>Read stored K/V directly</p>
              </div>
              <div class="rs-v-read-miss">
                <div class="rs-v-branch-title">Cache miss <span class="rs-v-tiles">${[5, 6].map(n => tile(n, 'miss')).join('')}</span></div>
                <div class="rs-v-reproject"><span>Gather from the memory token bank</span><b aria-hidden="true">↓</b><span>Apply the K/V projection</span></div>
              </div>
            </div>
            <div class="rs-v-join" aria-hidden="true"><span>↓</span><span>↓</span></div>
            <div class="rs-v-read-output ${step === 2 ? 'rs-v-active' : ''}"><strong>Requested historical K/V</strong><div class="rs-v-tiles">${[2, 3].map(n => tile(n, 'hit')).join('')}${[5, 6].map(n => tile(n, 'miss')).join('')}</div><strong><span aria-hidden="true">→</span> Attention</strong></div>
          </div>
          <p class="rs-v-explanation" aria-live="polite">${explanations[step]}</p>
          <p class="rs-v-note">One layer and head; illustrative group IDs. Cache contents are shown before this read.</p>`;
      });
    }
    root.addEventListener('click', event => {
      const button = event.target.closest('button[data-step]');
      if (!button || !root.contains(button)) return;
      step = Number(button.dataset.step);
      render();
    });
    render();
  }

  function initRollingStoryVisuals() {
    for (const [id, init] of [['history-demo', history], ['cache-demo', cache]]) {
      const root = document.getElementById(id);
      if (!root || root.dataset.rsReady) continue;
      root.dataset.rsReady = 'true';
      root.classList.add('rs-v');
      init(root);
    }
  }
  window.initRollingStoryVisuals = initRollingStoryVisuals;
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initRollingStoryVisuals);
  else initRollingStoryVisuals();
})();
