(function () {
  "use strict";

  if (document.documentElement.classList.contains("embedded")) return;
  var me = document.currentScript;
  var base = (me && me.getAttribute("data-base") !== null) ? me.getAttribute("data-base") : (me && me.src && me.src.indexOf("blob:") !== 0 ? me.src.replace(/assets\/search\.js(?:[?#].*)?$/, "") : "");
  var index = null, loading = false, pending = [];

  function fold(s) {
    return s.toLowerCase().replace(/[Ωω]/g, "omega").replace(/π/g, "pi").replace(/³/g, "3")
      .normalize("NFD").replace(/[̀-ͯ]/g, "");
  }
  function escapeHtml(s) {
    return s.replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; });
  }
  function escapeRe(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }
  function terms(q) { return fold(q).split(/\s+/).filter(function (t) { return t.length > 0; }); }
  function count(hay, t) { var n = 0, i = hay.indexOf(t); while (i !== -1 && n < 50) { n++; i = hay.indexOf(t, i + t.length); } return n; }

  function load(done) {
    if (index) { done(); return; }
    if (window.MEMOR_SEARCH) {
      index = window.MEMOR_SEARCH.map(function (e) {
        return { u: e.u, p: e.p, t: e.t, x: e.x, head: fold(e.p + " " + e.t), body: fold(e.x) };
      });
      done();
      return;
    }
    pending.push(done);
    if (loading) return;
    loading = true;
    var s = document.createElement("script");
    s.src = base + "assets/search-index.js";
    s.onload = function () {
      index = (window.MEMOR_SEARCH || []).map(function (e) {
        return { u: e.u, p: e.p, t: e.t, x: e.x, head: fold(e.p + " " + e.t), body: fold(e.x) };
      });
      pending.splice(0).forEach(function (f) { f(); });
    };
    s.onerror = function () { loading = false; };
    document.head.appendChild(s);
  }

  function search(q) {
    var ts = terms(q);
    if (!ts.length) return [];
    var phrase = ts.join(" "), hits = [];
    index.forEach(function (e) {
      var score = 0;
      for (var i = 0; i < ts.length; i++) {
        var h = count(e.head, ts[i]), b = count(e.body, ts[i]);
        if (!h && !b) return;
        score += 10 * h + Math.min(b, 20);
      }
      if (ts.length > 1) score += (e.head.indexOf(phrase) !== -1 ? 30 : 0) + (e.body.indexOf(phrase) !== -1 ? 15 : 0);
      hits.push({ e: e, score: score });
    });
    hits.sort(function (a, b) { return b.score - a.score; });
    return hits.slice(0, 31);
  }

  function snippet(e, q) {
    var raw = q.trim().toLowerCase().split(/\s+/).filter(Boolean), x = e.x, low = x.toLowerCase(), at = -1;
    for (var i = 0; i < raw.length && at === -1; i++) at = low.indexOf(raw[i]);
    var start = Math.max(0, at - 70), end = Math.min(x.length, (at === -1 ? 0 : at) + 150);
    var text = (start > 0 ? "…" : "") + x.slice(start, end) + (end < x.length ? "…" : "");
    var safe = escapeHtml(text);
    if (raw.length) safe = safe.replace(new RegExp("(" + raw.map(function (r) { return escapeRe(escapeHtml(r)); }).join("|") + ")", "gi"), "<mark>$1</mark>");
    return safe;
  }

  function target(e, q) {
    var hash = e.u.indexOf("#"), path = hash === -1 ? e.u : e.u.slice(0, hash), frag = hash === -1 ? "" : e.u.slice(hash);
    if (window.self !== window.top || location.protocol === "blob:") return base + path + frag;
    return base + path + "?q=" + encodeURIComponent(q.trim()) + frag;
  }

  function attach(box) {
    var input = box.querySelector("input");
    var panel = document.createElement("div");
    panel.className = "supp-search-results";
    panel.hidden = true;
    panel.setAttribute("role", "listbox");
    panel.id = "supp-search-results-" + Math.random().toString(36).slice(2, 8);
    input.setAttribute("aria-controls", panel.id);
    var scroller = box.closest("aside").querySelector(".guide-scroll");
    scroller.prepend(panel);
    var active = -1, items = [];

    function place() { scroller.scrollTop = 0; }
    function close() { panel.hidden = true; input.setAttribute("aria-expanded", "false"); active = -1; }
    function mark(i) {
      items.forEach(function (a, k) { a.classList.toggle("active", k === i); a.setAttribute("aria-selected", k === i ? "true" : "false"); });
      active = i;
      if (items[i]) items[i].scrollIntoView({ block: "nearest" });
    }
    function render() {
      var q = input.value;
      if (!q.trim()) { close(); return; }
      load(function () {
        if (input.value !== q) return;
        var hits = search(q), more = hits.length > 30;
        hits = hits.slice(0, 30);
        panel.innerHTML = '<p class="supp-search-count">' + (hits.length ? hits.length + (more ? "+" : "") + " result" + (hits.length === 1 ? "" : "s") : "No results") + "</p>"
          + hits.map(function (h) {
            var e = h.e, where = e.t && e.t !== e.p ? e.p + " › " + e.t : e.p;
            return '<a role="option" href="' + escapeHtml(target(e, q)) + '"><span class="supp-search-where">' + escapeHtml(where)
              + '</span><span class="supp-search-snippet">' + snippet(e, q) + "</span></a>";
          }).join("");
        items = Array.prototype.slice.call(panel.querySelectorAll("a"));
        active = -1;
        place();
        panel.hidden = false;
        input.setAttribute("aria-expanded", "true");
      });
    }
    panel.addEventListener("click", function (ev) { if (ev.target.closest("a")) close(); });
    input.addEventListener("focus", function () { load(function () {}); if (input.value.trim()) render(); });
    input.addEventListener("input", render);
    input.addEventListener("keydown", function (ev) {
      if (ev.key === "ArrowDown" && items.length) { ev.preventDefault(); mark(Math.min(active + 1, items.length - 1)); }
      else if (ev.key === "ArrowUp" && items.length) { ev.preventDefault(); mark(Math.max(active - 1, 0)); }
      else if (ev.key === "Enter") { var a = items[active >= 0 ? active : 0]; if (a && !panel.hidden) { ev.preventDefault(); a.click(); } }
      else if (ev.key === "Escape") { if (panel.hidden) input.blur(); close(); }
    });
    document.addEventListener("mousedown", function (ev) { if (!box.contains(ev.target) && !panel.contains(ev.target)) close(); });



  }

  var boxes = Array.prototype.slice.call(document.querySelectorAll(".supp-search"));
  boxes.forEach(attach);
  document.addEventListener("keydown", function (ev) {
    if (ev.key !== "/" || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    var el = document.activeElement, tag = el && el.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (el && el.isContentEditable)) return;
    if (boxes.length) { ev.preventDefault(); document.querySelector(".search-open").click(); }
  });

  var q = new URLSearchParams(window.location.search).get("q");
  if (q && q.trim()) {
    boxes.forEach(function (b) { b.querySelector("input").value = q; });
    var raw = q.trim().split(/\s+/).filter(function (t) { return t.length > 1; }).map(escapeRe);
    var root = document.querySelector("main");
    if (raw.length && root) {
      var re = new RegExp("(" + raw.join("|") + ")", "gi"), nodes = [];
      var walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
        acceptNode: function (n) {
          var p = n.parentNode;
          if (!p || p.closest("script, style, svg, math, select, option, textarea, button, mark, .mv, .supp-search")) return NodeFilter.FILTER_REJECT;
          re.lastIndex = 0;
          return re.test(n.nodeValue) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT;
        }
      });
      while (walker.nextNode() && nodes.length < 400) nodes.push(walker.currentNode);
      nodes.forEach(function (n) {
        var frag = document.createDocumentFragment(), parts = n.nodeValue.split(re);
        parts.forEach(function (part, i) {
          if (!part) return;
          if (i % 2) { var m = document.createElement("mark"); m.className = "search-hit"; m.textContent = part; frag.appendChild(m); }
          else frag.appendChild(document.createTextNode(part));
        });
        n.parentNode.replaceChild(frag, n);
      });
      var anchor = null;
      try { anchor = window.location.hash && document.getElementById(decodeURIComponent(window.location.hash.slice(1))); } catch (err) { anchor = null; }
      var first = anchor || document.querySelector("mark.search-hit");
      if (first) window.requestAnimationFrame(function () { first.scrollIntoView({ block: anchor ? "start" : "center" }); });
    }
  }
})();
