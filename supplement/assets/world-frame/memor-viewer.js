(function () {
  'use strict';

  var DATA = (window.MemorViewerData = window.MemorViewerData || {});
  var SHARED = (window.MemorViewerLayers = window.MemorViewerLayers || {});
  var SHARED_CACHE = {};
  var MAX_ACTIVE = 4, NARROW = 640;
  var active = [];
  var DEFAULT_COLORS = ['#c8642a', '#2f6db3', '#2a8658', '#a73577', '#7b727f', '#d4a017'];
  var REDUCED = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);

  var INK = 'var(--ink,#303030)', MUTED = 'var(--muted,#676767)', ACC = 'var(--accent,#a84708)', LINE = 'var(--line,#e3e3e3)';
  var CSS = [
    '.mv{position:relative;margin:12px 0 6px;font-family:inherit;color:' + INK + '}',
    '.mv,.mv *{box-sizing:border-box;border-radius:0}',
    '.mv-box{position:relative;background:#fff}',
    '.mv-stage{position:relative;width:100%;height:420px;border:1px solid ' + LINE + ';background:#fff;overflow:hidden;',
    'touch-action:none;cursor:grab;-webkit-user-select:none;user-select:none}',
    '.mv-stage.dark{background:#141414;border-color:#141414}',
    '.mv-stage canvas{position:absolute;left:0;top:0;display:block;width:100%;height:100%;outline:none}',
    '.mv-label{position:absolute;z-index:1;padding:2px 6px;font-size:10.5px;font-weight:700;line-height:1.35;letter-spacing:.09em;',
    'text-transform:uppercase;color:' + INK + ';background:rgba(255,255,255,.8);pointer-events:none;white-space:nowrap}',
    '.mv-stage.dark .mv-label{color:#eee;background:rgba(20,20,20,.7)}',
    '.mv-sep{position:absolute;z-index:1;background:' + LINE + ';pointer-events:none}',
    '.mv-stage.dark .mv-sep{background:#3a3a3a}',
    '.mv-cover,.mv-loading{position:absolute;left:0;top:0;right:0;bottom:0;z-index:1;display:flex;flex-direction:column;align-items:center;',
    'justify-content:center;gap:7px;text-align:center;padding:12px;color:' + MUTED + ';font-size:13px}',
    '.mv-cover{background:#fafafa;cursor:pointer}',
    '.mv-cover b{font-weight:700;font-size:15px;color:' + INK + '}',
    '.mv-cover .mv-go{font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:' + ACC + '}',
    '.mv-loading{background:rgba(255,255,255,.92);font-size:11px;letter-spacing:.14em;text-transform:uppercase;pointer-events:none}',
    '.mv-loading i{display:block;position:relative;width:120px;height:2px;background:' + LINE + ';overflow:hidden}',
    '.mv-loading i:after{content:"";position:absolute;left:0;top:0;bottom:0;width:40%;background:' + ACC + ';animation:mvbar 1.1s ease-in-out infinite}',
    '@keyframes mvbar{0%{transform:translateX(-100%)}100%{transform:translateX(260%)}}',
    '@media (prefers-reduced-motion:reduce){.mv-loading i:after{animation:none;width:100%}}',
    '.mv-hint{display:flex;flex-wrap:wrap;overflow-wrap:anywhere;justify-content:space-between;gap:2px 16px;margin:6px 0 0;font-size:10.5px;line-height:1.4;',
    'letter-spacing:.1em;text-transform:uppercase;color:' + MUTED + '}',
    '.mv-hint .mv-note{text-transform:none;letter-spacing:0;font-size:12px;font-style:italic}',
    '.mv-tl{display:flex;flex-wrap:wrap;align-items:center;gap:4px 10px;margin:8px 0 0;font-size:12px;color:' + MUTED + '}',
    '.mv-tl input[type=range]{flex:1 1 auto;min-width:60px;margin:0}',
    '.mv-tlab{min-width:8em;max-width:100%;margin-left:auto;overflow:hidden;text-overflow:ellipsis;font-size:10.5px;letter-spacing:.1em;text-transform:uppercase;white-space:nowrap;text-align:right;',
    'font-variant-numeric:tabular-nums}',
    '.mv-bar{display:flex;flex-wrap:wrap;align-items:center;gap:4px 16px;margin:7px 0 0;padding:6px 0 0;border-top:1px solid ' + LINE + ';',
    'font-size:13px;line-height:1.5;color:' + MUTED + '}',
    '.mv button{font:inherit;font-size:13px;line-height:1.5;margin:0;padding:1px 0;border:0;background:none;color:' + MUTED + ';cursor:pointer}',
    '.mv button:hover,.mv button.on{color:' + ACC + '}',
    '.mv .mv-play{min-width:4.2em;text-align:left;font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:' + ACC + '}',
    '.mv-bar{min-width:0;max-width:100%}.mv-bar label{display:inline-flex;align-items:center;gap:5px;max-width:100%;min-width:0;white-space:normal;',
    'overflow-wrap:anywhere;cursor:pointer}.mv-bar label span{min-width:0}',
    '.mv input[type=checkbox],.mv input[type=range]{accent-color:' + ACC + '}',
    '.mv input[type=checkbox]{margin:0}',
    '.mv-bar input[type=range]{width:84px;margin:0}',
    '.mv-swatch{display:inline-block;width:9px;height:9px;flex:none}',
    '.mv-more{display:none}.mv-more.open{display:contents}',
    '.mv-box:fullscreen{display:flex;flex-direction:column;padding:14px 18px;background:#fff;overflow:auto}',
    '.mv-box:fullscreen .mv-stage{flex:1 1 auto;height:auto!important;min-height:200px}',
    '.mv-box:-webkit-full-screen{display:flex;flex-direction:column;padding:14px 18px;background:#fff;width:100%;height:100%}',
    '.mv-box:-webkit-full-screen .mv-stage{flex:1 1 auto;height:auto!important}',
    '.mv-stage>.mv-inset{position:absolute;left:10px;top:10px;z-index:2;width:26%;max-width:300px;margin:0;padding:0;background:#fff;',
    'border:1px solid #fff;box-shadow:0 1px 6px rgba(0,0,0,.28);cursor:default;touch-action:auto}',
    '.mv-inset video,.mv-inset img{display:block;width:100%;height:auto;margin:0;border-radius:0}.mv-stage>.mv-inset video{opacity:.999}',
    '.mv-inset .input-label{margin:0;padding:3px 6px 0;font-size:11px;line-height:1.35;color:' + MUTED + ';text-align:left}',
    '.mv-inset .mv-itog{display:block;padding:1px 6px 3px;font-size:10px;letter-spacing:.1em;text-transform:uppercase}',
    '.mv-inset.mv-off{width:auto;background:rgba(255,255,255,.88);box-shadow:none}',
    '.mv-inset.mv-off video,.mv-inset.mv-off .input-label{display:none}',
    '.mv-box>.mv-inset{position:static;width:auto;max-width:60%;margin:0 0 8px;box-shadow:none;border:0}',
    '.mv-missing{padding:14px;color:#8a2b2b;font-size:13px;border:1px solid ' + LINE + '}'
  ].join('');

  function injectCss() {
    if (document.getElementById('mv-style')) return;
    var s = document.createElement('style');
    s.id = 'mv-style';
    s.textContent = CSS;
    document.head.appendChild(s);
  }

  function mk(tag, cls, parent, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function addv(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function mulv(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function len(a) { return Math.sqrt(dot(a, a)); }
  function nrm(a) { var l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }

  function lookAt(eye, target, up) {
    var f = nrm(sub(target, eye));
    var s = nrm(cross(f, up));
    if (!isFinite(s[0]) || len(cross(f, up)) < 1e-9) s = nrm(cross(f, Math.abs(f[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
    var u = cross(s, f);
    return new Float32Array([s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0,
      -dot(s, eye), -dot(u, eye), dot(f, eye), 1]);
  }
  function perspective(fovy, aspect, near, far) {
    var f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
  }
  function ortho(halfH, aspect, near, far) {
    var halfW = halfH * aspect, nf = 1 / (near - far);
    return new Float32Array([1 / halfW, 0, 0, 0, 0, 1 / halfH, 0, 0, 0, 0, 2 * nf, 0, 0, 0, (far + near) * nf, 1]);
  }
  function rowToCol(m) {
    return new Float32Array([m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13], m[2], m[6], m[10], m[14], m[3], m[7], m[11], m[15]]);
  }
  function mat4mul(a, b) {
    var o = new Float32Array(16);
    for (var c = 0; c < 4; c++) for (var r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
    return o;
  }
  function hexToRgb(h) {
    h = (h || '#888888').replace('#', '');
    if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    var v = parseInt(h, 16);
    return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
  }

  function b64bytes(s) {
    var bin = atob(s), n = bin.length, u = new Uint8Array(n);
    for (var i = 0; i < n; i++) u[i] = bin.charCodeAt(i);
    return u;
  }
  function dequant(layer) {
    var q = new Uint16Array(b64bytes(layer.q).buffer);
    var lo = layer.lo, hi = layer.hi, n = q.length / 3, out = new Float32Array(q.length);
    var s0 = (hi[0] - lo[0]) / 65535, s1 = (hi[1] - lo[1]) / 65535, s2 = (hi[2] - lo[2]) / 65535;
    for (var i = 0; i < n; i++) {
      out[3 * i] = lo[0] + q[3 * i] * s0;
      out[3 * i + 1] = lo[1] + q[3 * i + 1] * s1;
      out[3 * i + 2] = lo[2] + q[3 * i + 2] * s2;
    }
    return out;
  }
  function decodeColors(layer, n, fallback) {
    if (layer.rgb) return b64bytes(layer.rgb);
    var c = hexToRgb(layer.color || fallback), u = new Uint8Array(3 * n);
    for (var i = 0; i < n; i++) { u[3 * i] = c[0] * 255; u[3 * i + 1] = c[1] * 255; u[3 * i + 2] = c[2] * 255; }
    return u;
  }
  function decodeFloat(s) { return s ? new Float32Array(b64bytes(s).buffer) : null; }

  function resolveLayer(L) {
    if (!L || !L.ref) return L;
    var base = SHARED[L.ref];
    if (!base) return null;
    var o = {}, k;
    for (k in base) if (Object.prototype.hasOwnProperty.call(base, k)) o[k] = base[k];
    for (k in L) if (k !== 'ref' && Object.prototype.hasOwnProperty.call(L, k)) o[k] = L[k];
    o._ref = L.ref;
    return o;
  }
  function cached(L, name, fn) {
    if (!L._ref) return fn();
    var c = SHARED_CACHE[L._ref] || (SHARED_CACHE[L._ref] = {});
    if (!c[name]) c[name] = fn();
    return c[name];
  }
  var CAN_Z1 = typeof window.DecompressionStream === 'function' && typeof window.Response === 'function' && typeof window.Blob === 'function';
  function decodeZ1(L) {
    var stream = new Blob([b64bytes(L.z)]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Response(stream).arrayBuffer().then(function (buf) {
      var b = new Uint8Array(buf), n = L.n, pos = new Float32Array(3 * n), st = (L.q !== undefined ? L.q : L.step), a, i, acc, z, H, Lo, o;
      if (b.length < 6 * n) throw new Error('truncated point data');
      for (a = 0; a < 3; a++) {
        H = a * n; Lo = (3 + a) * n; acc = 0; o = L.lo[a];
        for (i = 0; i < n; i++) {
          z = (b[H + i] << 8) | b[Lo + i];
          acc = (acc + ((z >>> 1) ^ -(z & 1))) & 65535;
          pos[3 * i + a] = o + acc * st;
        }
      }
      var col = null;
      if (L.rgb && b.length >= 9 * n) {
        var M = (1 << (L.cb || 8)) - 1, lut = new Uint8Array(M + 1), g = 0, rg = 0, bb = 0, off = 6 * n, z0, z1, z2;
        for (i = 0; i <= M; i++) lut[i] = Math.round(i * 255 / M);
        col = new Uint8Array(3 * n);
        for (i = 0; i < n; i++) {
          z0 = b[off + i]; z1 = b[off + n + i]; z2 = b[off + 2 * n + i];
          g = (g + ((z0 >>> 1) ^ -(z0 & 1))) & M;
          rg = (rg + ((z1 >>> 1) ^ -(z1 & 1))) & M;
          bb = (bb + ((z2 >>> 1) ^ -(z2 & 1))) & M;
          col[3 * i] = lut[(g + rg) & M]; col[3 * i + 1] = lut[g]; col[3 * i + 2] = lut[(g + bb) & M];
        }
      }
      return { pos: pos, col: col };
    });
  }
  function z1Slot(L) {
    if (L.ref) return SHARED_CACHE[L.ref] || (SHARED_CACHE[L.ref] = {});
    return L;
  }
  function prepareScene(scene) {
    var jobs = [];
    scene.layers.forEach(function (L0) {
      var L = resolveLayer(L0);
      if (!L || L.enc !== 'z1') return;
      var slot = z1Slot(L0);
      if (slot._z1) return;
      if (!slot._z1p) slot._z1p = decodeZ1(L).then(function (r) { slot._z1 = r; });
      jobs.push(slot._z1p);
    });
    return jobs.length ? Promise.all(jobs) : null;
  }
  function needsZ1(scene) {
    return scene.layers.some(function (L0) { var L = resolveLayer(L0); return L && L.enc === 'z1'; });
  }

  function layerCount(L) { L = resolveLayer(L); return L && L.kind === 'points' ? (L.n || 0) : 0; }

  function decodeScene(scene) {
    if (scene._decoded) return scene._decoded;
    var layers = [], missing = [];
    for (var li = 0; li < scene.layers.length; li++) {
      var L = resolveLayer(scene.layers[li]);
      if (!L) { missing.push(scene.layers[li].ref); L = { kind: 'none', label: scene.layers[li].label || 'missing' }; }
      var d = { src: L, kind: L.kind, label: L.label || L.kind, step: (L.step === undefined ? null : L.step), cumulative: !!L.cumulative };
      var fallback = DEFAULT_COLORS[li % DEFAULT_COLORS.length];
      d.tsnap = (L.kind === 'points' && typeof L.t === 'number') ? L.t : null;
      if (L.kind === 'points' && L.enc === 'z1') {
        var zd = z1Slot(scene.layers[li])._z1 || { pos: new Float32Array(0), col: null };
        d.pos = zd.pos;
        d.n = d.pos.length / 3;
        d.col = zd.col || decodeColors({ color: L.color }, d.n, fallback);
      } else if (L.kind === 'points' || L.kind === 'lines') {
        d.pos = cached(L, 'pos', function () { return dequant(L); });
        d.n = d.pos.length / 3;
        d.col = L.rgb ? cached(L, 'rgb', function () { return b64bytes(L.rgb); }) : decodeColors(L, d.n, fallback);
      }
      if (L.kind === 'points') {
        d.size = L.size || 1;
        d.world = +(L.world_size || scene.world_size || 0);
        d.square = !!(L.square || scene.square);
        d.dense = (L.style || scene.style || (L.enc === 'z1' ? 'dense' : 'splat')) === 'dense';
      } else if (L.kind === 'lines') {
        d.offsets = L.offsets || [0, d.n];
        d.t = L.t ? cached(L, 't', function () { return decodeFloat(L.t); }) : null;
        d.width = L.width || 2.5;
        d.ontop = !!L.ontop;
      } else if (L.kind === 'cameras') {
        d.c2w = L.c2w; d.fovy = L.fovy; d.aspect = L.aspect; d.colors = L.colors || null;
        d.color = L.color || fallback; d.highlight = L.highlight || [];
        d.highlightColor = L.highlight_color || '#b76896';
        d.t = L.t || null; d.width = L.width || 1.4; d.ontop = L.ontop !== false; d.scale = L.scale || 1;
      }
      layers.push(d);
    }
    scene._decoded = { layers: layers, missing: missing };
    return scene._decoded;
  }

  function sceneBounds(dec) {
    var xs = [[], [], []];
    function sample(pos, maxN) {
      var n = pos.length / 3, step = Math.max(1, Math.floor(n / maxN));
      for (var i = 0; i < n; i += step) { xs[0].push(pos[3 * i]); xs[1].push(pos[3 * i + 1]); xs[2].push(pos[3 * i + 2]); }
    }
    dec.layers.forEach(function (d) { if (d.kind === 'points') sample(d.pos, 20000); });
    if (!xs[0].length) {
      dec.layers.forEach(function (d) {
        if (d.kind === 'lines') sample(d.pos, 20000);
        if (d.kind === 'cameras') d.c2w.forEach(function (m) { xs[0].push(m[3]); xs[1].push(m[7]); xs[2].push(m[11]); });
      });
    }
    if (!xs[0].length) return { center: [0, 0, 0], extent: 1 };
    var lo = [], hi = [];
    for (var a = 0; a < 3; a++) {
      xs[a].sort(function (p, q) { return p - q; });
      var n = xs[a].length;
      lo[a] = xs[a][Math.floor(0.02 * (n - 1))];
      hi[a] = xs[a][Math.ceil(0.98 * (n - 1))];
    }
    var ext = len(sub(hi, lo));
    return { center: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2], extent: ext > 0 ? ext : 1 };
  }
  function estimateUp(scene, dec) {
    if (scene.up) return nrm(scene.up);
    var acc = [0, 0, 0], n = 0;
    dec.layers.forEach(function (d) {
      if (d.kind !== 'cameras') return;
      d.c2w.forEach(function (m) { acc = addv(acc, [-m[1], -m[5], -m[9]]); n++; });
    });
    if (n && len(acc) > 1e-6) return nrm(acc);
    return [0, 0, 1];
  }
  function meanForward(dec, up) {
    var acc = [0, 0, 0];
    dec.layers.forEach(function (d) {
      if (d.kind !== 'cameras') return;
      d.c2w.forEach(function (m) { acc = addv(acc, [m[2], m[6], m[10]]); });
    });
    acc = sub(acc, mulv(up, dot(acc, up)));
    if (len(acc) < 1e-6) acc = cross(up, Math.abs(up[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]);
    return nrm(acc);
  }

  var VS_POINTS = [
    'attribute vec3 a_pos; attribute vec3 a_col;',
    'uniform mat4 u_mvp; uniform float u_size; uniform float u_world; uniform float u_ppu; uniform float u_ppv; uniform float u_maxs; uniform float u_mins;',
    'uniform float u_feather; uniform float u_dv;',
    'varying vec3 v_col; varying float v_s; varying float v_ps; varying float v_d; varying float v_R; varying float v_z; varying float v_su;',
    'void main(){ gl_Position = u_mvp*vec4(a_pos,1.0); float s = u_size;',
    '  if (u_world > 0.0) { s = u_world*u_ppu/max(gl_Position.w, 1e-6); v_su = s; s = clamp(s, u_mins, u_maxs); } else v_su = s;',
    '  v_s = s; v_ps = u_feather > 0.5 ? s + (u_dv > 0.5 ? smoothstep(2.5, 3.5, s) : (s > 2.5 ? 1.0 : 0.0)) : s; gl_PointSize = v_ps; v_col = a_col;',
    '  v_d = gl_Position.w; v_z = 0.5*gl_Position.z/gl_Position.w + 0.5; v_R = 0.5*s*gl_Position.w/u_ppv; }'
  ].join('\n');
  var FS_POINTS = [
    'varying vec3 v_col; varying float v_s; varying float v_ps; varying float v_d; varying float v_R; varying float v_z; varying float v_su;',
    'uniform float u_round; uniform float u_pass; uniform float u_df;',
    '#ifdef MV_SPHERE',
    'uniform float u_A; uniform float u_B; uniform float u_K; uniform float u_ortho; uniform float u_sph; uniform float u_lam;',
    '#endif',
    'void main(){ float a = 1.0; vec2 pc = gl_PointCoord - 0.5; float r = length(pc)*v_ps; float R = 0.5*v_s;',
    '  if (u_round > 0.5) { float hard = r <= R + 0.35 ? 1.0 : 0.0;',
    '    a = u_df > 0.5 ? mix(hard, clamp(R - r + 0.5, 0.0, 1.0), smoothstep(2.5, 3.5, v_s)) : (v_s > 2.5 ? clamp(R - r + 0.5, 0.0, 1.0) : hard); }',
    '  if (u_pass < 0.5) { if (a < 0.999) discard; } else if (u_pass < 1.5) { if (a < 0.004 || a >= 0.999) discard; }',
    '  else if (u_pass < 2.5) { if (a < 0.5) discard; } else { if (a < 0.02 || a >= 0.5) discard; }',
    '  vec3 col = v_col;',
    '#ifdef MV_SPHERE',
    '  float q = min(r/max(R, 0.5), 1.0); float h = sqrt(max(0.0, 1.0 - q*q));',
    '  if (u_lam > 0.0 && u_round > 0.5) { vec3 n = normalize(vec3(pc.x*v_ps, -pc.y*v_ps, h*max(R, 0.5)));',
    '    col *= 1.0 - u_lam*(1.0 - max(dot(n, vec3(-0.36, 0.48, 0.8)), 0.0)); }',
    '  float dz = (u_sph > 0.5 && u_round > 0.5) ? v_R*h : 0.0;',
    '  gl_FragDepthEXT = dz <= 0.0 ? gl_FragCoord.z : (u_ortho > 0.5 ? clamp(v_z - dz*u_K, 0.0, 1.0) :',
    '    clamp(u_A - u_B/max(v_d - dz, 1e-6), 0.0, 1.0));',
    '#endif',
    '  gl_FragColor = vec4(col, u_pass < 0.5 ? clamp(v_su/64.0, 0.004, 1.0) : (u_pass < 2.5 && u_pass > 1.5 ? 0.0 : a)); }'
  ].join('\n');
  var FS_HEAD_SPHERE = '#extension GL_EXT_frag_depth : enable\n#define MV_SPHERE 1\nprecision highp float;\n';
  var FS_HEAD_PLAIN = 'precision mediump float;\n';
  var VS_LINES = [
    'attribute vec3 a_pos; attribute vec3 a_other; attribute float a_side; attribute vec3 a_col; attribute float a_t;',
    'uniform mat4 u_mvp; uniform vec2 u_res; uniform float u_width; uniform float u_time;',
    'varying vec3 v_col; varying float v_hide;',
    'void main(){',
    '  vec4 c0 = u_mvp*vec4(a_pos,1.0); vec4 c1 = u_mvp*vec4(a_other,1.0);',
    '  float w0 = max(c0.w, 1e-6); float w1 = max(c1.w, 1e-6);',
    '  vec2 s0 = c0.xy/w0*u_res*0.5; vec2 s1 = c1.xy/w1*u_res*0.5;',
    '  vec2 d = s1 - s0; float l = length(d); d = l > 1e-6 ? d/l : vec2(1.0,0.0);',
    '  vec2 n = vec2(-d.y, d.x);',
    '  c0.xy += n*a_side*u_width*0.5/(u_res*0.5)*c0.w;',
    '  gl_Position = c0; v_col = a_col; v_hide = (a_t > u_time) ? 1.0 : 0.0;',
    '}'
  ].join('\n');
  var FS_LINES = [
    'precision mediump float; varying vec3 v_col; varying float v_hide;',
    'void main(){ if (v_hide > 0.5) discard; gl_FragColor = vec4(v_col,1.0); }'
  ].join('\n');
  var VS_QUAD = 'attribute vec2 a_xy; void main(){ gl_Position = vec4(a_xy, 0.0, 1.0); }';
  var FS_EDL = [
    '#extension GL_EXT_frag_depth : enable',
    '#ifdef GL_FRAGMENT_PRECISION_HIGH',
    'precision highp float;',
    '#else',
    'precision mediump float;',
    '#endif',
    'uniform sampler2D u_col; uniform sampler2D u_dep; uniform vec2 u_px; uniform vec4 u_rect;',
    'uniform float u_rad; uniform float u_str; uniform float u_thr; uniform float u_k; uniform float u_rel; uniform float u_ppv; uniform float u_near; uniform float u_far; uniform float u_ortho; uniform vec3 u_bg;',
    'float ld(float d){ float z = u_ortho > 0.5 ? u_near + d*(u_far - u_near) : 2.0*u_near*u_far/(u_far + u_near - (2.0*d - 1.0)*(u_far - u_near));',
    '  return log2(max(z, 1e-6)); }',
    'float tap(vec2 q, bool bg, float lc, float thr, inout float sum, inout float cnt, inout float nc, inout float con){',
    '  q = clamp(q, u_rect.xy + 0.5, u_rect.zw - 0.5); float dn = texture2D(u_dep, q*u_px).r;',
    '  if (dn >= 1.0) return 0.0;',
    '  cnt += 1.0; float e = bg ? 1.0 : max(0.0, lc - ld(dn) - thr); if (!bg) sum += e; if (e > 0.0) nc += 1.0;',
    '  if (bg) con += abs(dot(texture2D(u_col, q*u_px).rgb - u_bg, vec3(0.299, 0.587, 0.114)));',
    '  return 1.0; }',
    'void main(){',
    '  vec2 p = gl_FragCoord.xy; vec4 c = texture2D(u_col, p*u_px); float d = texture2D(u_dep, p*u_px).r;',
    '  bool bg = d >= 1.0; float lc = bg ? 0.0 : ld(d); float thr = bg ? u_thr : max(u_thr, log2(1.0 + u_rel*32.0*c.a/u_ppv));',
    '  float sum = 0.0; float cnt = 0.0; float nc = 0.0; float con = 0.0; float gap = 0.0;',
    '  for (int i = 0; i < 4; i++) { float a = float(i)*0.7853982; vec2 o = vec2(cos(a), sin(a))*u_rad;',
    '    float t0 = tap(p + o, bg, lc, thr, sum, cnt, nc, con); float t1 = tap(p - o, bg, lc, thr, sum, cnt, nc, con);',
    '    if (t0*t1 > 0.5) gap = 1.0; }',
    '  float s = bg ? (gap > 0.5 ? 1.0 : 1.0 - 0.3*min(1.0, cnt/3.0)*min(1.0, u_str)*clamp(2.5*con/max(cnt, 1.0), 0.0, 1.0)) :',
    '    max(0.45, exp(-sum/8.0*u_k*u_str));',
    '  if (!bg) s = 1.0 - (1.0 - s)*clamp(4.0*abs(dot(c.rgb - u_bg, vec3(0.299, 0.587, 0.114))), 0.15, 1.0);',
    '  if (nc >= 6.0) s = 1.0;',
    '  gl_FragColor = vec4(c.rgb*s, 1.0);',
    '  gl_FragDepthEXT = bg ? 1.0 : d; }'
  ].join('\n');

  function compile(gl, vs, fs) {
    function sh(type, src) {
      var s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }
    var p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    var info = { prog: p, attr: {}, uni: {} };
    var na = gl.getProgramParameter(p, gl.ACTIVE_ATTRIBUTES), nu = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS), i, a;
    for (i = 0; i < na; i++) { a = gl.getActiveAttrib(p, i); info.attr[a.name] = gl.getAttribLocation(p, a.name); }
    for (i = 0; i < nu; i++) { a = gl.getActiveUniform(p, i); info.uni[a.name] = gl.getUniformLocation(p, a.name); }
    return info;
  }
  function buffer(gl, data) {
    var b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    return b;
  }
  function segmentQuads(segs) {
    var S = segs.t.length;
    var pos = new Float32Array(S * 18), oth = new Float32Array(S * 18), side = new Float32Array(S * 6);
    var col = new Uint8Array(S * 18), tt = new Float32Array(S * 6);
    var ends = [0, 0, 1, 1, 0, 1], sides = [1, -1, -1, -1, -1, 1];
    for (var s = 0; s < S; s++) {
      for (var k = 0; k < 6; k++) {
        var e = ends[k], o = 1 - e, vi = s * 6 + k;
        for (var a = 0; a < 3; a++) {
          pos[3 * vi + a] = segs.p[6 * s + 3 * e + a];
          oth[3 * vi + a] = segs.p[6 * s + 3 * o + a];
          col[3 * vi + a] = segs.c[6 * s + 3 * e + a];
        }
        side[vi] = sides[k];
        tt[vi] = segs.t[s];
      }
    }
    return { pos: pos, oth: oth, side: side, col: col, t: tt, count: S * 6 };
  }
  function polylineSegments(d) {
    var S = 0, i, k;
    for (i = 0; i + 1 < d.offsets.length; i++) S += Math.max(0, d.offsets[i + 1] - d.offsets[i] - 1);
    var p = new Float32Array(6 * S), c = new Uint8Array(6 * S), t = new Float32Array(S), s = 0;
    for (i = 0; i + 1 < d.offsets.length; i++) {
      for (k = d.offsets[i]; k + 1 < d.offsets[i + 1]; k++) {
        for (var a = 0; a < 3; a++) {
          p[6 * s + a] = d.pos[3 * k + a]; p[6 * s + 3 + a] = d.pos[3 * (k + 1) + a];
          c[6 * s + a] = d.col[3 * k + a]; c[6 * s + 3 + a] = d.col[3 * (k + 1) + a];
        }
        t[s] = d.t ? Math.max(d.t[k], d.t[k + 1]) : -1e30;
        s++;
      }
    }
    return { p: p, c: c, t: t };
  }
  function frustumSegments(d, size) {
    var M = d.c2w.length, S = M * 8;
    var p = new Float32Array(6 * S), c = new Uint8Array(6 * S), t = new Float32Array(S), s = 0, hl = {};
    d.highlight.forEach(function (i) { hl[i] = true; });
    for (var m = 0; m < M; m++) {
      var R = d.c2w[m], fy = (d.fovy && d.fovy[m] !== undefined ? d.fovy[m] : 50) * Math.PI / 180;
      var asp = d.aspect && d.aspect[m] !== undefined ? d.aspect[m] : 1.5;
      var dep = size * (hl[m] ? 1.6 : 1), hy = Math.tan(fy / 2) * dep, hx = hy * asp;
      var C = [R[3], R[7], R[11]];
      var corners = [[-hx, -hy, dep], [hx, -hy, dep], [hx, hy, dep], [-hx, hy, dep]].map(function (q) {
        return [R[0] * q[0] + R[1] * q[1] + R[2] * q[2] + C[0], R[4] * q[0] + R[5] * q[1] + R[6] * q[2] + C[1],
                R[8] * q[0] + R[9] * q[1] + R[10] * q[2] + C[2]];
      });
      var rgb = hexToRgb(d.colors && d.colors[m] ? d.colors[m] : d.color);
      if (hl[m]) rgb = hexToRgb(d.highlightColor);
      var pairs = [[C, corners[0]], [C, corners[1]], [C, corners[2]], [C, corners[3]],
                   [corners[0], corners[1]], [corners[1], corners[2]], [corners[2], corners[3]], [corners[3], corners[0]]];
      for (var q = 0; q < 8; q++) {
        for (var a = 0; a < 3; a++) {
          p[6 * s + a] = pairs[q][0][a]; p[6 * s + 3 + a] = pairs[q][1][a];
          c[6 * s + a] = c[6 * s + 3 + a] = Math.round(rgb[a] * 255);
        }
        t[s] = d.t ? d.t[m] : -1e30;
        s++;
      }
    }
    return { p: p, c: c, t: t };
  }
  function gridOf(sc) {
    var nv = sc.views && sc.views.length ? sc.views.length : 1;
    var cols = Math.max(1, Math.min(nv, sc.columns || nv)), rows = Math.ceil(nv / cols);
    var rowH = sc.height || (cols <= 2 ? 420 : (cols === 3 ? 360 : 300));
    if (!sc.columns && !sc.height) rowH = nv > 2 ? 360 : 420;
    return { nv: nv, cols: cols, rows: rows, rowH: rowH };
  }
  function escapeHtml(s) {
    return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; });
  }
  function fsElement() { return document.fullscreenElement || document.webkitFullscreenElement || null; }

  function Viewer(el) {
    var self = this;
    this.el = el;
    this.id = el.getAttribute('data-mv');
    this.scene = DATA[this.id];
    this.live = false;
    this.visible = false;
    if (!this.scene) {
      el.innerHTML = '<div class="mv-missing">3D data "' + escapeHtml(this.id) + '" is missing.</div>';
      return;
    }
    var sc = this.scene;
    this.noAuto = REDUCED || sc.autorotate === false;
    this.autoMode = sc.autorotate === 'spin' ? 'spin' : 'sweep';
    el.innerHTML = '';
    this.box = mk('div', 'mv-box', el);
    this.stage = mk('div', 'mv-stage', this.box);
    this.stage.classList.toggle('dark', !!sc.dark);
    this.setupInset();
    this.showCover();
    this.layout();
    if (window.ResizeObserver) {
      this.ro = new ResizeObserver(function () { if (self.el.clientWidth !== self._w) self.layout(); else self.draw(); });
      this.ro.observe(el);
      this.ro.observe(this.stage);
    }
  }

  Viewer.prototype.setupInset = function () {
    var self = this, fig = this.el.closest ? this.el.closest('figure') : null;
    if (!fig || fig.querySelectorAll('.mv[data-mv]').length !== 1) return;
    var inp = fig.querySelector('.input');
    if (!inp || inp.classList.contains('strip') || !inp.querySelector('video') || this.el.contains(inp)) return;
    inp.classList.add('mv-inset');
    var tog = mk('button', 'mv-itog', inp, 'Hide input');
    tog.type = 'button';
    tog.addEventListener('click', function () {
      var off = !inp.classList.contains('mv-off');
      inp.classList.toggle('mv-off', off);
      tog.textContent = off ? 'Show input' : 'Hide input';
      self.placeLabels();
    });
    ['pointerdown', 'wheel', 'touchstart', 'dblclick'].forEach(function (ev) {
      inp.addEventListener(ev, function (e) { e.stopPropagation(); }, { passive: true });
    });
    var vid = inp.querySelector('video');
    vid.addEventListener('loadedmetadata', function () { self.layout(); });
    this.inset = inp;
    this.insetVideo = vid;
  };

  Viewer.prototype.showCover = function () {
    var self = this, sc = this.scene, npts = 0;
    sc.layers.forEach(function (L) { npts += layerCount(L); });
    var cover = mk('div', 'mv-cover', this.stage);
    cover.innerHTML = '<b>' + escapeHtml(sc.title || 'Interactive 3D view') + '</b><span>' +
      (npts ? npts.toLocaleString('en-US') + ' points' : 'Interactive 3D view') + '</span><span class="mv-go">Click to load the 3D view</span>';
    cover.addEventListener('click', function () { self.userClosed = false; self.activate(); });
    this.cover = cover;
  };

  Viewer.prototype.layout = function () {
    var g = gridOf(this.scene), w = this.el.clientWidth || 800;
    this._w = this.el.clientWidth;
    this.narrow = w < NARROW;
    if (this.narrow && g.cols > 1) { g.cols = 1; g.rows = g.nv; }
    this.g = g;
    this.stage.style.height = (g.rowH * g.rows) + 'px';
    if (this.inset) {
      var above = this.narrow || this.scene.inset === false, v = this.insetVideo;
      var asp = v && v.videoWidth && v.videoHeight ? v.videoWidth / v.videoHeight :
        (v && +v.getAttribute('width') && +v.getAttribute('height') ? +v.getAttribute('width') / +v.getAttribute('height') : 16 / 9);
      if (above && this.inset.parentNode !== this.box) this.box.insertBefore(this.inset, this.stage);
      if (!above && this.inset.parentNode !== this.stage) this.stage.appendChild(this.inset);
      this.insetAbove = above;
      this.inset.style.maxWidth = above ? Math.round(asp < 1 ? 60 * asp : 60) + '%' : '';
      this.inset.style.width = above ? '' : Math.max(120, Math.min(300, 0.4 * w / g.cols)) + 'px';
      if (v) {
        v.style.width = ''; v.style.margin = '';
        if (!above) {
          var boxW = parseFloat(this.inset.style.width), labH = this.inset.offsetHeight - v.offsetHeight;
          v.style.width = Math.max(60, Math.min(boxW, (0.6 * g.rowH - labH) * asp)) + 'px';
          v.style.margin = '0 auto';
        }
      }
    }
    if (this.live) this.placeOverlays();
    this.draw();
  };

  Viewer.prototype.placeOverlays = function () {
    var g = this.g, self = this, j, sep;
    (this.overlays || []).forEach(function (e) { if (e.parentNode) e.parentNode.removeChild(e); });
    this.overlays = [];
    this.labels = [];
    this.views.forEach(function (v, i) {
      if (!v.label) { self.labels.push(null); return; }
      var lab = mk('div', 'mv-label', self.stage, v.label);
      self.labels.push(lab);
      self.overlays.push(lab);
    });
    for (j = 1; j < g.cols; j++) {
      sep = mk('div', 'mv-sep', this.stage);
      sep.style.cssText = 'top:0;bottom:0;width:1px;left:' + (100 * j / g.cols) + '%';
      this.overlays.push(sep);
    }
    for (j = 1; j < g.rows; j++) {
      sep = mk('div', 'mv-sep', this.stage);
      sep.style.cssText = 'left:0;right:0;height:1px;top:' + (100 * j / g.rows) + '%';
      this.overlays.push(sep);
    }
    this.placeLabels();
  };

  Viewer.prototype.placeLabels = function () {
    var g = this.g, inset = this.inset && !this.insetAbove && !this.inset.classList.contains('mv-off');
    (this.labels || []).forEach(function (lab, i) {
      if (!lab) return;
      var col = i % g.cols, row = Math.floor(i / g.cols);
      lab.style.top = 'calc(' + (100 * row / g.rows) + '% + 8px)';
      if (i === 0 && inset) { lab.style.left = ''; lab.style.right = 'calc(' + (100 * (g.cols - 1) / g.cols) + '% + 8px)'; }
      else { lab.style.right = ''; lab.style.left = 'calc(' + (100 * col / g.cols) + '% + 8px)'; }
    });
  };

  Viewer.prototype.activate = function () {
    if (this.live || this.loading || !this.scene) return;
    while (active.length >= MAX_ACTIVE) {
      var victim = null;
      for (var i = 0; i < active.length; i++) if (!active[i].visible) { victim = active[i]; break; }
      if (!victim) victim = active[0];
      victim.deactivate();
    }
    var self = this;
    active.push(this);
    this.loading = true;
    if (this.cover && this.cover.parentNode) this.cover.parentNode.removeChild(this.cover);
    this.cover = null;
    this.canvas = mk('canvas', '', null);
    this.stage.insertBefore(this.canvas, this.stage.firstChild);
    this.loader = mk('div', 'mv-loading', this.stage);
    this.loader.innerHTML = '<span>Loading 3D view...</span><i></i>';
    function fail(msg) {
      var k = active.indexOf(self);
      if (k >= 0) active.splice(k, 1);
      self.live = false;
      self.loading = false;
      self.stage.innerHTML = '<div class="mv-missing">' + escapeHtml(msg) + '</div>';
      self.loader = null;
    }
    function go() {
      if (!self.loading) return;
      self.loading = false;
      try {
        self.start();
      } catch (e) {
        fail('This browser could not start WebGL: ' + e.message);
        return;
      }
      if (self.loader && self.loader.parentNode) self.loader.parentNode.removeChild(self.loader);
      self.loader = null;
    }
    setTimeout(function () {
      if (!self.loading) return;
      if (needsZ1(self.scene) && !CAN_Z1) {
        fail('This browser cannot decode these point clouds; please use a current Chrome, Firefox, Safari or Edge.');
        return;
      }
      var t0 = window.performance ? performance.now() : 0, p = prepareScene(self.scene);
      if (!p) { go(); return; }
      p.then(function () { self.decodeMs = window.performance ? Math.round(performance.now() - t0) : 0; go(); },
        function (e) { if (self.loading) fail('The 3D data could not be decoded: ' + (e && e.message ? e.message : e)); });
    }, 20);
  };

  Viewer.prototype.deactivate = function () {
    if (!this.live && !this.loading) return;
    this.loading = false;
    if (this.syncVideo) this.unbindSync();
    var ext = this.gl && this.gl.getExtension('WEBGL_lose_context');
    if (ext) ext.loseContext();
    this.live = false;
    this.gl = null;
    this.fx = null;
    var idx = active.indexOf(this);
    if (idx >= 0) active.splice(idx, 1);
    [this.canvas, this.loader, this.bar, this.hint, this.tlRow, this.stRow].concat(this.overlays || []).forEach(function (e) {
      if (e && e.parentNode) e.parentNode.removeChild(e);
    });
    this.overlays = [];
    this.labels = [];
    this.canvas = this.loader = this.bar = this.hint = this.tlRow = this.stRow = null;
    if (fsElement() === this.box) (document.exitFullscreen || document.webkitExitFullscreen || function () {}).call(document);
    this.showCover();
  };

  Viewer.prototype.start = function () {
    var self = this, sc = this.scene, dec = decodeScene(sc), canvas = this.canvas;
    this.dec = dec;
    var attrs = { antialias: true, alpha: false, preserveDrawingBuffer: true };
    var gl = canvas.getContext('webgl', attrs) || canvas.getContext('experimental-webgl', attrs);
    if (!gl) throw new Error('no WebGL context');
    this.gl = gl;
    this.live = true;
    this.dark = !!sc.dark;
    this.stage.classList.toggle('dark', this.dark);
    var hp = gl.getShaderPrecisionFormat && gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT);
    this.sphere = false;
    if (gl.getExtension('EXT_frag_depth') && hp && hp.precision > 0) {
      try { this.progP = compile(gl, VS_POINTS, FS_HEAD_SPHERE + FS_POINTS); this.sphere = true; } catch (e) { this.sphere = false; }
    }
    if (!this.sphere) this.progP = compile(gl, VS_POINTS, FS_HEAD_PLAIN + FS_POINTS);
    this.splatMax = typeof sc.splat_max === 'number' && sc.splat_max > 0 ? sc.splat_max : 0.02;
    this.lambert = typeof sc.lambert === 'number' ? sc.lambert : 0;
    this.progL = compile(gl, VS_LINES, FS_LINES);
    this.fx = null;
    var ptsL = dec.layers.filter(function (d) { return d.kind === 'points'; });
    this.allDense = ptsL.length > 0 && ptsL.every(function (d) { return d.dense; });
    this.edlOn = sc.edl === undefined ? !this.allDense : (sc.edl !== false && sc.edl !== 0);
    this.edlStrength = typeof sc.edl === 'number' ? sc.edl : 1;
    if (gl.getExtension('WEBGL_depth_texture') && gl.getExtension('EXT_frag_depth')) {
      try {
        this.progE = compile(gl, VS_QUAD, FS_EDL);
        this.quad = buffer(gl, new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]));
        this.fx = { w: 0, h: 0 };
      } catch (e) { this.fx = null; }
    }
    this.bounds = sceneBounds(dec);
    this.up = estimateUp(sc, dec);
    this.pointSize = sc.pointSize || (this.allDense ? 2 : 2.5);
    this.basePointSize = this.pointSize;
    var psr = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE);
    this.maxPointSize = (psr && psr[1]) ? Math.min(psr[1], 96) : 64;
    this.camScale = this.camScale || 1;
    this.hidden = {};
    this.time = sc.time ? (sc.time.init !== undefined ? sc.time.init : sc.time.max) : 1e30;
    this.step = sc.steps ? (sc.steps.init !== undefined ? sc.steps.init : sc.steps.names.length - 1) : null;
    this.views = sc.views && sc.views.length ? sc.views : [{ label: '', layers: dec.layers.map(function (_, i) { return i; }) }];
    this.ortho = false;
    this.gpu = dec.layers.map(function (d) {
      if (d.kind === 'points') return { pos: buffer(gl, d.pos), col: buffer(gl, d.col), count: d.n };
      if (d.kind === 'lines') return self.uploadSegments(segmentQuads(polylineSegments(d)));
      return null;
    });
    this.rebuildCameras();
    this.layout();
    this.placeOverlays();
    this.resetView();
    this.buildBar();
    this.bindInput();
    this.bindSync();
    this.t0 = 0;
    this.autoT = 0;
    if (sc.time && !this.syncVideo && sc.autoplay !== false && !REDUCED) this.setPlaying(true);
    if (sc.steps && sc.steps.autoplay && !REDUCED) this.setStepPlaying(true);
    this.draw();
  };

  Viewer.prototype.uploadSegments = function (q) {
    var gl = this.gl;
    return { quad: true, pos: buffer(gl, q.pos), oth: buffer(gl, q.oth), side: buffer(gl, q.side), col: buffer(gl, q.col),
             t: buffer(gl, q.t), count: q.count };
  };
  Viewer.prototype.rebuildCameras = function () {
    var self = this, size = this.bounds.extent * 0.02 * this.camScale;
    this.dec.layers.forEach(function (d, i) {
      if (d.kind !== 'cameras') return;
      var g = self.gpu[i];
      if (g) ['pos', 'oth', 'side', 'col', 't'].forEach(function (k) { self.gl.deleteBuffer(g[k]); });
      self.gpu[i] = self.uploadSegments(segmentQuads(frustumSegments(d, size * (d.scale || 1))));
    });
  };
  Viewer.prototype.resetView = function () {
    var sc = this.scene, b = this.bounds, up = this.up;
    var target = sc.view && sc.view.target ? sc.view.target : b.center, eye;
    if (sc.view && sc.view.eye) {
      eye = sc.view.eye;
    } else {
      var fwd = meanForward(this.dec, up), dist = b.extent * 0.95, el = 30 * Math.PI / 180;
      eye = addv(target, addv(mulv(fwd, -dist * Math.cos(el)), mulv(up, dist * Math.sin(el))));
    }
    var off = sub(eye, target);
    this.target = target.slice();
    this.dist = len(off) || b.extent;
    var e1 = this.refAxis(), e2 = cross(up, e1);
    var u = dot(off, up), x = dot(off, e1), y = dot(off, e2);
    this.elev = Math.atan2(u, Math.sqrt(x * x + y * y));
    this.azim = Math.atan2(y, x);
    this.azim0 = this.azim;
    this.autoT = 0;
    this.fovy = (sc.view && sc.view.fovy ? sc.view.fovy : 45) * Math.PI / 180;
  };
  Viewer.prototype.refAxis = function () {
    var up = this.up, a = Math.abs(up[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    return nrm(sub(a, mulv(up, dot(a, up))));
  };
  Viewer.prototype.eye = function () {
    var e1 = this.refAxis(), e2 = cross(this.up, e1), ce = Math.cos(this.elev);
    var dir = addv(addv(mulv(e1, ce * Math.cos(this.azim)), mulv(e2, ce * Math.sin(this.azim))), mulv(this.up, Math.sin(this.elev)));
    return addv(this.target, mulv(dir, this.dist));
  };

  Viewer.prototype.buildBar = function () {
    var self = this, sc = this.scene, dec = this.dec, box = this.box;
    var coarse = !!(window.matchMedia && window.matchMedia('(pointer: coarse)').matches);
    var hint = mk('div', 'mv-hint', box);
    mk('span', '', hint, coarse ? 'One finger to orbit \u00b7 pinch to zoom \u00b7 two fingers to pan' :
      'Drag to orbit \u00b7 scroll to zoom \u00b7 shift + drag to pan');
    var note = sc.note || (dec.missing.length ? 'Shared layer missing: ' + dec.missing.join(', ') : '');
    if (note) mk('span', 'mv-note', hint, note);
    this.hint = hint;
    function row(onPlay, min, max, step, value, onInput, aria) {
      var r = mk('div', 'mv-tl', box), b = mk('button', 'mv-play', r, 'Play');
      b.type = 'button';
      b.addEventListener('click', onPlay);
      var s = mk('input', '', r);
      s.type = 'range'; s.min = min; s.max = max; s.step = step; s.value = value;
      s.setAttribute('aria-label', aria);
      s.addEventListener('input', function () { onInput(parseFloat(s.value)); });
      var lab = mk('span', 'mv-tlab', r);
      return { row: r, btn: b, range: s, lab: lab };
    }
    if (sc.time) {
      var T = sc.time;
      this.tui = row(function () { self.touched(); self.togglePlay(); }, T.min, T.max, T.step || 1, this.time, function (v) {
        self.touched();
        if (self.syncVideo) self.seekVideo(v); else self.setPlaying(false);
        self.setTime(v);
      }, T.label || 'Time');
      this.tlRow = this.tui.row;
      this.setTime(this.time);
    }
    if (sc.steps) {
      var S = sc.steps;
      this.sui = row(function () { self.touched(); self.setStepPlaying(!self.splaying); }, 0, S.names.length - 1, 1, this.step, function (v) {
        self.touched(); self.setStepPlaying(false); self.setStep(v);
      }, S.label || 'Step');
      this.stRow = this.sui.row;
      this.setStep(this.step);
    }
    var bar = mk('div', 'mv-bar', box);
    this.bar = bar;
    function button(text, fn, parent) {
      var b = mk('button', '', parent || bar, text);
      b.type = 'button';
      b.addEventListener('click', fn);
      return b;
    }
    function check(text, on, fn, parent, swatch) {
      var l = mk('label', '', parent || bar), cb = mk('input', '', l);
      cb.type = 'checkbox';
      cb.checked = on;
      cb.addEventListener('change', function () { fn(cb.checked); });
      if (swatch) mk('span', 'mv-swatch', l).style.background = swatch;
      mk('span', '', l, text);
      return cb;
    }
    function slider(text, min, max, step, value, fn, parent) {
      var l = mk('label', '', parent || bar);
      mk('span', '', l, text);
      var r = mk('input', '', l);
      r.type = 'range'; r.min = min; r.max = max; r.step = step; r.value = value;
      r.addEventListener('input', function () { fn(parseFloat(r.value)); });
      return r;
    }
    var seen = {};
    dec.layers.forEach(function (d, i) {
      if (seen[d.label] || d.kind === 'none') return;
      seen[d.label] = true;
      if (d.src.hidden) self.hidden[d.label] = true;
      var col = d.src.color || (d.kind === 'cameras' ? d.color : null);
      check(d.label, !d.src.hidden, function (on) { self.hidden[d.label] = !on; self.draw(); }, bar,
        col || (d.src.rgb ? 'linear-gradient(90deg,#c46,#6a4,#46c)' : DEFAULT_COLORS[i % DEFAULT_COLORS.length]));
    });
    var hasPts = dec.layers.some(function (d) { return d.kind === 'points'; });
    var hasCams = dec.layers.some(function (d) { return d.kind === 'cameras'; });
    if (hasPts) slider('Point size', 1, 8, 0.5, this.pointSize, function (v) { self.pointSize = v; self.draw(); });
    if (hasCams) slider('Camera size', 0.2, 4, 0.1, this.camScale, function (v) { self.camScale = v; self.rebuildCameras(); self.draw(); });
    if (hasPts && this.fx) this.edlBox = check('Shading', this.edlOn, function (on) { self.edlOn = on; self.draw(); });
    button('Reset view', function () { self.resetView(); self.draw(); });
    var b = this.box;
    if ((b.requestFullscreen || b.webkitRequestFullscreen) && (document.fullscreenEnabled || document.webkitFullscreenEnabled)) {
      this.fsBtn = button('Fullscreen', function () {
        if (fsElement() === b) (document.exitFullscreen || document.webkitExitFullscreen).call(document);
        else { var p = (b.requestFullscreen || b.webkitRequestFullscreen).call(b); if (p && p.catch) p.catch(function () {}); }
      });
    }
    var more = mk('span', 'mv-more');
    var moreBtn = button('More', function () {
      var open = !more.classList.contains('open');
      more.classList.toggle('open', open);
      moreBtn.classList.toggle('on', open);
      moreBtn.textContent = open ? 'Less' : 'More';
    });
    bar.appendChild(more);
    check('Orthographic', false, function (on) { self.ortho = on; self.draw(); }, more);
    check('Dark background', this.dark, function (on) { self.dark = on; self.stage.classList.toggle('dark', on); self.draw(); }, more);
  };

  Viewer.prototype.onFs = function () {
    if (!this.fsBtn) return;
    this.fsBtn.textContent = fsElement() === this.box ? 'Exit fullscreen' : 'Fullscreen';
    this.draw();
  };

  function fmtNum(v) { return String(Math.round(v * 1000) / 1000); }
  Viewer.prototype.setTime = function (v) {
    var T = this.scene.time;
    this.time = v;
    if (!this.tui) return;
    if (Math.abs(parseFloat(this.tui.range.value) - v) > 1e-9) this.tui.range.value = v;
    var lab = T.label || 'Time', nm = T.names ? T.names[Math.round(v - T.min)] : undefined;
    this.tui.lab.textContent = nm !== undefined ? lab + ' ' + nm : lab + ' ' + fmtNum(v) + ' / ' + fmtNum(T.max);
    this.draw();
  };
  Viewer.prototype.setStep = function (v) {
    var S = this.scene.steps;
    this.step = v;
    if (!this.sui) return;
    if (parseFloat(this.sui.range.value) !== v) this.sui.range.value = v;
    this.sui.lab.textContent = (S.label || 'Step') + ': ' + S.names[v];
    this.draw();
  };
  Viewer.prototype.isPlaying = function () { return this.syncVideo ? !this.syncVideo.paused : !!this.playing; };
  Viewer.prototype.updatePlayBtn = function () {
    if (this.tui) this.tui.btn.textContent = this.isPlaying() ? 'Pause' : 'Play';
    if (this.sui) this.sui.btn.textContent = this.splaying ? 'Pause' : 'Play';
  };
  Viewer.prototype.togglePlay = function () {
    if (this.syncVideo) {
      var v = this.syncVideo;
      if (v.paused) { var p = v.play(); if (p && p.catch) p.catch(function () {}); } else v.pause();
    } else this.setPlaying(!this.playing);
  };
  Viewer.prototype.setPlaying = function (on) {
    var T = this.scene.time;
    if (!T) return;
    if (on && !this.playing) this.tacc = this.time >= T.max ? 0 : this.time - T.min;
    this.playing = on;
    this.updatePlayBtn();
    this.kick();
  };
  Viewer.prototype.setStepPlaying = function (on) {
    if (!this.scene.steps) return;
    if (on && !this.splaying) this.sacc = this.step >= this.scene.steps.names.length - 1 ? 0 : this.step;
    this.splaying = on;
    this.updatePlayBtn();
    this.kick();
  };

  Viewer.prototype.bindSync = function () {
    if (!this.scene.time) return;
    var vids = document.querySelectorAll('video[data-mv-sync]'), self = this, v = null;
    for (var i = 0; i < vids.length; i++) if (vids[i].getAttribute('data-mv-sync') === this.id) { v = vids[i]; break; }
    if (!v) return;
    this.syncVideo = v;
    this._syncH = function () { self.syncFromVideo(); self.updatePlayBtn(); self.kick(); };
    ['play', 'pause', 'seeked', 'timeupdate', 'loadedmetadata'].forEach(function (ev) { v.addEventListener(ev, self._syncH); });
    this.syncFromVideo();
    this.updatePlayBtn();
  };
  Viewer.prototype.unbindSync = function () {
    var v = this.syncVideo, self = this;
    ['play', 'pause', 'seeked', 'timeupdate', 'loadedmetadata'].forEach(function (ev) { v.removeEventListener(ev, self._syncH); });
    this.syncVideo = null;
  };
  Viewer.prototype.syncFromVideo = function () {
    var v = this.syncVideo, T = this.scene.time, d = v && v.duration;
    if (!v || !(d > 0) || !isFinite(d)) return;
    var st = T.step || 1, t = T.min + (v.currentTime / d) * (T.max - T.min);
    t = Math.max(T.min, Math.min(T.max, T.min + Math.round((t - T.min) / st) * st));
    if (t !== this.time) this.setTime(t);
  };
  Viewer.prototype.seekVideo = function (t) {
    var v = this.syncVideo, T = this.scene.time, d = v.duration;
    if (d > 0 && isFinite(d) && T.max > T.min) v.currentTime = Math.min(d - 1e-3, Math.max(0, (t - T.min) / (T.max - T.min) * d));
  };

  Viewer.prototype.touched = function () {
    if (!this.userTouched) { this.userTouched = true; this.azim0 = this.azim; }
  };
  Viewer.prototype.autoActive = function () { return !this.noAuto && !this.userTouched; };
  Viewer.prototype.wantsLoop = function () {
    return this.live && this.visible && !document.hidden &&
      (this.autoActive() || this.playing || this.splaying || !!(this.syncVideo && !this.syncVideo.paused));
  };
  Viewer.prototype.kick = function () {
    if (this._loop || !this.wantsLoop()) return;
    var self = this, last = null;
    this._loop = true;
    function frame(now) {
      if (!self.wantsLoop()) {
        self._loop = false;
        if (self._dirty && self.visible) { self._dirty = false; self.render(); }
        return;
      }
      var dt = last === null ? 0 : Math.min(0.25, (now - last) / 1000);
      last = now;
      self.advance(dt);
      if (self.autoActive() || self._dirty) { self._dirty = false; self.render(); }
      window.requestAnimationFrame(frame);
    }
    window.requestAnimationFrame(frame);
  };
  Viewer.prototype.advance = function (dt) {
    var sc = this.scene;
    if (this.autoActive()) {
      this.autoT += dt;
      this.azim = this.autoMode === 'spin' ? this.azim0 + this.autoT * 2 * Math.PI / 40 :
        this.azim0 + (15 * Math.PI / 180) * Math.sin(2 * Math.PI * this.autoT / 12);
    }
    if (this.syncVideo) this.syncFromVideo();
    else if (this.playing && sc.time) {
      var T = sc.time, range = T.max - T.min, st = T.step || 1, fps = T.fps || Math.min(8, Math.max(range, st) / 2.5);
      this.tacc += dt * fps;
      if (this.tacc > range + fps * 1.0) this.tacc = 0;
      var t = T.min + Math.min(range, Math.floor(this.tacc / st + 1e-6) * st);
      if (t !== this.time) this.setTime(t);
    }
    if (this.splaying && sc.steps) {
      var n = sc.steps.names.length;
      this.sacc += dt * (sc.steps.fps || 1);
      if (this.sacc >= n + 1) this.sacc = 0;
      var s = Math.min(n - 1, Math.floor(this.sacc));
      if (s !== this.step) this.setStep(s);
    }
  };

  Viewer.prototype.bindInput = function () {
    var self = this, c = this.canvas, mode = null, lx = 0, ly = 0, pinch = null;
    function pan(dx, dy) {
      var eye = self.eye(), f = nrm(sub(self.target, eye)), r = nrm(cross(f, self.up)), u = cross(r, f);
      var h = (self.canvas.clientHeight || 1) / (self.g.rows || 1), k = 2 * self.dist * Math.tan(self.fovy / 2) / h;
      self.target = addv(self.target, addv(mulv(r, -dx * k), mulv(u, dy * k)));
    }
    function rot(dx, dy) {
      self.azim -= dx * 0.008;
      self.elev = Math.max(-1.55, Math.min(1.55, self.elev + dy * 0.008));
    }
    c.addEventListener('contextmenu', function (e) { e.preventDefault(); });
    c.addEventListener('pointerdown', function (e) {
      self.touched();
      if (e.pointerType === 'touch') return;
      mode = (e.button === 2 || e.shiftKey) ? 'pan' : 'rot';
      lx = e.clientX; ly = e.clientY;
      c.setPointerCapture(e.pointerId);
      self.stage.style.cursor = 'grabbing';
    });
    c.addEventListener('pointermove', function (e) {
      if (!mode || e.pointerType === 'touch') return;
      var dx = e.clientX - lx, dy = e.clientY - ly;
      lx = e.clientX; ly = e.clientY;
      if (mode === 'rot') rot(dx, dy); else pan(dx, dy);
      self.draw();
    });
    function end() { mode = null; self.stage.style.cursor = ''; }
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('wheel', function (e) {
      e.preventDefault();
      self.touched();
      self.dist *= Math.exp(Math.max(-0.5, Math.min(0.5, e.deltaY * 0.0015)));
      self.draw();
    }, { passive: false });
    c.addEventListener('dblclick', function () { self.resetView(); self.draw(); });
    this.box.addEventListener('keydown', function () { self.touched(); });
    function touchInfo(e) {
      var a = e.touches[0], b = e.touches[1];
      return { x: (a.clientX + b.clientX) / 2, y: (a.clientY + b.clientY) / 2, d: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) };
    }
    c.addEventListener('touchstart', function (e) {
      self.touched();
      if (e.touches.length === 1) { mode = 'trot'; lx = e.touches[0].clientX; ly = e.touches[0].clientY; }
      if (e.touches.length === 2) { mode = 'pinch'; pinch = touchInfo(e); }
      e.preventDefault();
    }, { passive: false });
    c.addEventListener('touchmove', function (e) {
      if (mode === 'trot' && e.touches.length === 1) {
        var t = e.touches[0];
        rot(t.clientX - lx, t.clientY - ly);
        lx = t.clientX; ly = t.clientY;
      } else if (mode === 'pinch' && e.touches.length === 2) {
        var p = touchInfo(e);
        if (pinch && p.d > 0) self.dist *= pinch.d / p.d;
        if (pinch) pan(p.x - pinch.x, p.y - pinch.y);
        pinch = p;
      }
      self.draw();
      e.preventDefault();
    }, { passive: false });
    c.addEventListener('touchend', function (e) {
      if (e.touches.length === 1) { mode = 'trot'; lx = e.touches[0].clientX; ly = e.touches[0].clientY; pinch = null; }
      else if (!e.touches.length) { mode = null; pinch = null; }
    });
  };

  Viewer.prototype.visibleLayer = function (d, snap) {
    if (this.hidden[d.label]) return false;
    if (d.tsnap !== null && d.tsnap !== undefined) {
      if (d.tsnap > this.time || !snap || snap[d.label] !== d.tsnap) return false;
    }
    if (d.step !== null && this.step !== null) {
      if (d.cumulative || (this.scene.steps && this.scene.steps.cumulative)) return d.step <= this.step;
      return d.step === this.step;
    }
    return true;
  };
  Viewer.prototype.draw = function () {
    if (!this.live) return;
    this._dirty = true;
    if (!this.visible) return;
    this.kick();
    if (this._loop || this._pending) return;
    var self = this;
    this._pending = true;
    window.requestAnimationFrame(function () {
      self._pending = false;
      if (self._dirty && !self._loop) { self._dirty = false; self.render(); }
    });
  };

  Viewer.prototype.ensureTargets = function (W, H) {
    var gl = this.gl, fx = this.fx;
    if (fx.fb && fx.w === W && fx.h === H) return true;
    if (W > (fx.max || (fx.max = gl.getParameter(gl.MAX_TEXTURE_SIZE))) || H > fx.max) return false;
    if (fx.fb) { gl.deleteFramebuffer(fx.fb); gl.deleteTexture(fx.col); gl.deleteTexture(fx.dep); }
    function tex(fmt, type) {
      var t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, fmt, W, H, 0, fmt, type, null);
      return t;
    }
    fx.col = tex(gl.RGBA, gl.UNSIGNED_BYTE);
    fx.dep = tex(gl.DEPTH_COMPONENT, gl.UNSIGNED_INT);
    gl.bindTexture(gl.TEXTURE_2D, null);
    fx.fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fx.fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, fx.col, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, fx.dep, 0);
    var ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (!ok) {
      this.fx = null;
      if (this.edlBox) this.edlBox.parentNode.style.display = 'none';
      return false;
    }
    fx.w = W; fx.h = H;
    return true;
  };

  Viewer.prototype.render = function () {
    if (!this.live || !this.gl || (this.gl.isContextLost && this.gl.isContextLost())) return;
    var gl = this.gl, c = this.canvas, dpr = Math.min(window.devicePixelRatio || 1, 2);
    var W = Math.max(1, Math.round(c.clientWidth * dpr)), H = Math.max(1, Math.round(c.clientHeight * dpr));
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    var bg = this.dark ? [0.078, 0.078, 0.078] : [1, 1, 1];
    var fx = (this.fx && this.ensureTargets(W, H)) ? this.fx : null;
    var g = this.g, nv = this.views.length, eye = this.eye(), view = lookAt(eye, this.target, this.up);
    var near = Math.max(this.dist * 0.005, this.bounds.extent * 1e-4), far = this.dist + this.bounds.extent * 20;
    var tanh = Math.tan(this.fovy / 2), panels = [], vi, k, d, p;
    this.dA = 0.5 + 0.5 * (far + near) / (far - near);
    this.dB = far * near / (far - near);
    this.dK = 1 / (2 * far);
    for (vi = 0; vi < nv; vi++) {
      var col = vi % g.cols, row = Math.floor(vi / g.cols);
      var x0 = Math.round(col * W / g.cols), x1 = Math.round((col + 1) * W / g.cols);
      var y1 = H - Math.round(row * H / g.rows), y0 = H - Math.round((row + 1) * H / g.rows);
      var vw = x1 - x0, vh = y1 - y0;
      if (vw < 1 || vh < 1) continue;
      var proj = this.ortho ? ortho(this.dist * tanh, vw / vh, -far, far) : perspective(this.fovy, vw / vh, near, far);
      var st = this.views[vi].step_transforms, sm = (st && this.step !== null && st[this.step]) ? st[this.step] : null;
      var mvp = sm ? mat4mul(proj, mat4mul(view, rowToCol(sm))) : mat4mul(proj, view);
      var ppu = this.ortho ? vh / (2 * this.dist * tanh) : vh / (2 * tanh);
      var ppv = ppu;
      if (sm) {
        var det = sm[0] * (sm[5] * sm[10] - sm[6] * sm[9]) - sm[1] * (sm[4] * sm[10] - sm[6] * sm[8]) + sm[2] * (sm[4] * sm[9] - sm[5] * sm[8]);
        ppu *= Math.pow(Math.abs(det), 1 / 3) || 1;
      }
      var idx = this.views[vi].layers, snap = {};
      for (k = 0; k < idx.length; k++) {
        d = this.dec.layers[idx[k]];
        if (d && d.tsnap !== null && d.tsnap !== undefined && d.tsnap <= this.time &&
            (snap[d.label] === undefined || d.tsnap > snap[d.label])) snap[d.label] = d.tsnap;
      }
      panels.push({ x0: x0, y0: y0, vw: vw, vh: vh, mvp: mvp, ppu: ppu, ppv: ppv, snap: snap, idx: idx });
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, fx ? fx.fb : null);
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, W, H);
    gl.clearColor(bg[0], bg[1], bg[2], fx ? 0 : 1);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.SCISSOR_TEST);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
    for (vi = 0; vi < panels.length; vi++) {
      p = panels[vi];
      gl.viewport(p.x0, p.y0, p.vw, p.vh);
      gl.scissor(p.x0, p.y0, p.vw, p.vh);
      for (var pass = 0; pass < 2; pass++) {
        if (pass) { gl.enable(gl.BLEND); gl.depthMask(false); }
        for (k = 0; k < p.idx.length; k++) {
          d = this.dec.layers[p.idx[k]];
          if (!d || d.kind !== 'points' || !this.visibleLayer(d, p.snap)) continue;
          if (d.dense) this.drawPoints(p.idx[k], p, dpr, pass ? 3 : 2);
          else this.drawPoints(p.idx[k], p, dpr, pass);
        }
        if (pass) { gl.disable(gl.BLEND); gl.depthMask(true); }
      }
    }
    if (fx) {
      var E = this.progE;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.disable(gl.SCISSOR_TEST);
      gl.viewport(0, 0, W, H);
      gl.clearColor(bg[0], bg[1], bg[2], 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.SCISSOR_TEST);
      gl.useProgram(E.prog);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, fx.col);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, fx.dep);
      gl.uniform1i(E.uni.u_col, 0); gl.uniform1i(E.uni.u_dep, 1);
      gl.uniform2f(E.uni.u_px, 1 / W, 1 / H);
      gl.uniform1f(E.uni.u_rad, 1.4 * dpr);
      gl.uniform1f(E.uni.u_thr, 0.035);
      gl.uniform1f(E.uni.u_k, 100);
      gl.uniform1f(E.uni.u_rel, 3);
      gl.uniform1f(E.uni.u_str, this.edlOn ? this.edlStrength : 0);
      gl.uniform1f(E.uni.u_near, this.ortho ? -far : near);
      gl.uniform1f(E.uni.u_far, far);
      gl.uniform1f(E.uni.u_ortho, this.ortho ? 1 : 0);
      gl.uniform3f(E.uni.u_bg, bg[0], bg[1], bg[2]);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
      gl.enableVertexAttribArray(E.attr.a_xy);
      gl.vertexAttribPointer(E.attr.a_xy, 2, gl.FLOAT, false, 0, 0);
      gl.depthFunc(gl.ALWAYS);
      for (vi = 0; vi < panels.length; vi++) {
        p = panels[vi];
        gl.viewport(p.x0, p.y0, p.vw, p.vh);
        gl.scissor(p.x0, p.y0, p.vw, p.vh);
        gl.uniform4f(E.uni.u_rect, p.x0, p.y0, p.x0 + p.vw, p.y0 + p.vh);
        gl.uniform1f(E.uni.u_ppv, p.ppv);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
      gl.disableVertexAttribArray(E.attr.a_xy);
      gl.depthFunc(gl.LESS);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, null);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, null);
    }
    for (vi = 0; vi < panels.length; vi++) {
      p = panels[vi];
      gl.viewport(p.x0, p.y0, p.vw, p.vh);
      gl.scissor(p.x0, p.y0, p.vw, p.vh);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      for (k = 0; k < p.idx.length; k++) {
        d = this.dec.layers[p.idx[k]];
        if (d && d.kind !== 'points' && !d.ontop && this.visibleLayer(d, p.snap)) this.drawSegs(p.idx[k], p.mvp, p.vw, p.vh, dpr);
      }
      gl.disable(gl.DEPTH_TEST);
      for (k = 0; k < p.idx.length; k++) {
        d = this.dec.layers[p.idx[k]];
        if (d && d.kind !== 'points' && d.ontop && this.visibleLayer(d, p.snap)) this.drawSegs(p.idx[k], p.mvp, p.vw, p.vh, dpr);
      }
    }
  };

  Viewer.prototype.drawPoints = function (i, p, dpr, pass) {
    var gl = this.gl, P = this.progP, g = this.gpu[i], d = this.dec.layers[i];
    if ((pass === 1 || pass === 3) && d.square) return;
    if (pass === 3 && !d.world && this.pointSize * (d.size || 1) * dpr <= 2.5) return;
    gl.useProgram(P.prog);
    gl.uniformMatrix4fv(P.uni.u_mvp, false, p.mvp);
    gl.uniform1f(P.uni.u_size, this.pointSize * (d.size || 1) * dpr);
    var wsz = d.world ? d.world * (d.size || 1) * this.pointSize / (this.basePointSize || 2.5) : 0;
    gl.uniform1f(P.uni.u_world, wsz);
    gl.uniform1f(P.uni.u_ppu, p.ppu || 1);
    var base = this.pointSize * (d.size || 1) * dpr;
    if (d.dense) {
      gl.uniform1f(P.uni.u_mins, Math.max(1, base));
      gl.uniform1f(P.uni.u_maxs, Math.min(this.maxPointSize || 64, Math.max(base, 4 * dpr)));
    } else {
      gl.uniform1f(P.uni.u_mins, 1);
      gl.uniform1f(P.uni.u_maxs, Math.min(this.maxPointSize || 64, Math.max(4 * dpr, this.splatMax * (p.vh || 600))));
    }
    gl.uniform1f(P.uni.u_round, d.square ? 0 : 1);
    gl.uniform1f(P.uni.u_feather, d.square ? 0 : 1);
    gl.uniform1f(P.uni.u_dv, d.dense ? 1 : 0);
    gl.uniform1f(P.uni.u_df, d.dense ? 1 : 0);
    gl.uniform1f(P.uni.u_pass, pass);
    gl.uniform1f(P.uni.u_ppv, p.ppv || 1);
    if (this.sphere) {
      gl.uniform1f(P.uni.u_A, this.dA);
      gl.uniform1f(P.uni.u_B, this.dB);
      gl.uniform1f(P.uni.u_K, this.dK);
      gl.uniform1f(P.uni.u_ortho, this.ortho ? 1 : 0);
      gl.uniform1f(P.uni.u_sph, d.dense ? 0 : 1);
      if (P.uni.u_lam) gl.uniform1f(P.uni.u_lam, this.lambert);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, g.pos);
    gl.enableVertexAttribArray(P.attr.a_pos);
    gl.vertexAttribPointer(P.attr.a_pos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, g.col);
    gl.enableVertexAttribArray(P.attr.a_col);
    gl.vertexAttribPointer(P.attr.a_col, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.drawArrays(gl.POINTS, 0, g.count);
  };

  Viewer.prototype.drawSegs = function (i, mvp, vw, vh, dpr) {
    var gl = this.gl, P = this.progL, g = this.gpu[i], d = this.dec.layers[i];
    if (!g || !g.count) return;
    gl.useProgram(P.prog);
    gl.uniformMatrix4fv(P.uni.u_mvp, false, mvp);
    gl.uniform2f(P.uni.u_res, vw, vh);
    gl.uniform1f(P.uni.u_width, d.width * dpr);
    gl.uniform1f(P.uni.u_time, this.time);
    var spec = [['a_pos', g.pos, 3, gl.FLOAT, false], ['a_other', g.oth, 3, gl.FLOAT, false], ['a_side', g.side, 1, gl.FLOAT, false],
                ['a_col', g.col, 3, gl.UNSIGNED_BYTE, true], ['a_t', g.t, 1, gl.FLOAT, false]];
    for (var s = 0; s < spec.length; s++) {
      var loc = P.attr[spec[s][0]];
      if (loc === undefined || loc < 0) continue;
      gl.bindBuffer(gl.ARRAY_BUFFER, spec[s][1]);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, spec[s][2], spec[s][3], spec[s][4], 0, 0);
    }
    gl.drawArrays(gl.TRIANGLES, 0, g.count);
  };

  var viewers = [];
  function init() {
    injectCss();
    var els = document.querySelectorAll('.mv[data-mv]'), fresh = [];
    for (var i = 0; i < els.length; i++) {
      if (els[i]._mv) continue;
      var v = new Viewer(els[i]);
      els[i]._mv = v;
      viewers.push(v);
      fresh.push(v);
    }
    if (!init.wired) {
      init.wired = true;
      var onFs = function () { viewers.forEach(function (v) { if (v.live) v.onFs(); }); };
      document.addEventListener('fullscreenchange', onFs);
      document.addEventListener('webkitfullscreenchange', onFs);
      document.addEventListener('visibilitychange', function () { viewers.forEach(function (v) { if (v.live) v.kick(); }); });
    }
    if (!window.IntersectionObserver) return;
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        var v = en.target._mv;
        if (!v) return;
        v.visible = en.isIntersecting;
        if (en.isIntersecting && !v.live && !v.userClosed) v.activate();
        if (en.isIntersecting && v.live) { v.kick(); if (v._dirty) v.draw(); }
      });
    }, { rootMargin: '150px 0px' });
    fresh.forEach(function (v) { if (v.scene) io.observe(v.el); });
  }

  window.MemorViewer = { init: init, data: DATA, layers: SHARED, version: '3.0.2' };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
