(() => {
  'use strict';
  const text = (x, y, lines, cls = '') => `<text class="pr-text ${cls}" x="${x}" y="${y}" text-anchor="middle">${lines.map((line, i) => `<tspan x="${x}" dy="${i ? 15 : 0}">${line}</tspan>`).join('')}</text>`;
  function diagram(updated) {
    const id = updated ? 'pr-after' : 'pr-before';
    const memoryBottom = 132;
    const memoryCenter = updated ? 180 : 114;
    const arrow = (d, kind = 'read') => `<path class="pr-path pr-${kind}" d="${d}" marker-end="url(#${id}-${kind})"/>`;
    let body = `<svg viewBox="0 0 360 350" role="img" aria-labelledby="${id}-title ${id}-desc">
      <title id="${id}-title">${updated ? 'Re-decode after adding new memory tokens' : 'Decode an earlier image from the available memory'}</title>
      <desc id="${id}-desc">The same image queries enter the same pose decoder. ${updated ? 'Earlier memory tokens are unchanged. Newly appended memory tokens enlarge the keys and values read by cross-attention, allowing the earlier image’s pose prediction to change.' : 'Cross-attention reads the memory tokens currently available and produces a pose estimate for that image.'}</desc>
      <defs>${['read', 'query'].map(kind => `<marker id="${id}-${kind}" markerWidth="6" markerHeight="6" refX="5.5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" class="pr-arrow-${kind}"/></marker>`).join('')}</defs>`;
    body += text(memoryCenter, 22, [updated ? 'Larger memory set Mₜ₊₁' : 'Memory set Mₜ'], 'pr-heading');
    body += `<rect class="pr-memory-set" x="12" y="40" width="${updated ? 336 : 204}" height="${memoryBottom - 40}" rx="7"/>`;
    body += `<rect class="pr-memory" x="24" y="52" width="180" height="68" rx="4"/>`;
    body += text(114, 76, ['Earlier memory tokens'], 'pr-memory-label');
    [43, 81, 119, 157].forEach((x, i) => {
      body += `<rect class="pr-token" x="${x}" y="94" width="28" height="18" rx="2"/>`;
      body += text(x + 14, 107, [i === 2 ? '…' : ['m₁', 'm₂', '', 'mₙ'][i]], 'pr-token-label');
    });
    if (updated) {
      body += `<rect class="pr-new-memory" x="216" y="52" width="120" height="68" rx="4"/>`;
      body += text(276, 68, ['Appended', 'Memory tokens'], 'pr-new-label');
      [237, 281].forEach((x, i) => {
        body += `<rect class="pr-token" x="${x}" y="94" width="34" height="18" rx="2"/>`;
        body += text(x + 17, 107, [i ? '…' : 'mₙ₊₁'], 'pr-token-label');
      });
    }
    body += arrow(`M${memoryCenter},${memoryBottom} V162 H259 V205`);
    body += text(282, 184, ['K, V'], 'pr-small');
    body += `<rect class="pr-query-box" x="12" y="205" width="126" height="62" rx="5"/>`;
    body += text(75, 228, ['Image i queries', 'Same Qᵢ'], 'pr-query-label');
    body += arrow('M138,236 H170', 'query');
    body += `<rect class="pr-decoder" x="170" y="205" width="178" height="62" rx="5"/>`;
    body += text(259, 228, ['Pose decoder', 'cross-attention'], 'pr-decoder-label');
    body += arrow('M259,267 V305', 'query');
    body += text(309, 289, ['pose head'], 'pr-small');
    body += `<rect class="pr-output ${updated ? 'pr-output-updated' : ''}" x="170" y="305" width="178" height="36" rx="5"/>`;
    body += text(259, 327, [updated ? 'Revised pose estimate' : 'Earlier pose estimate'], 'pr-output-label');
    return body + '</svg>';
  }
  function init() {
    const root = document.getElementById('revision-mechanism');
    if (!root || root.dataset.prReady) return;
    root.dataset.prReady = 'true';
    root.classList.add('pr-revision');
    root.innerHTML = `<div class="pr-invariant">Same earlier image queries · Same decoder weights · Earlier memory tokens unchanged</div>
      <div class="pr-grid">
        <figure class="pr-card"><h4>Before new views arrive</h4>${diagram(false)}<figcaption>The image’s pose is decoded from the memory available at that time.</figcaption></figure>
        <figure class="pr-card pr-card-updated"><h4>After new views arrive</h4>${diagram(true)}<figcaption>Added tokens change the memory read by cross-attention, so re-decoding can revise the pose.</figcaption></figure>
      </div>`;
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
