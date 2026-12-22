(function () {
  "use strict";
  var D = window.BB_DATA;
  if (!D) return;

  function text(v, m) {
    return v === null || v === undefined ? "–" : (v * m[3]).toFixed(m[4]);
  }

  function ranks(items, col, m) {
    var shown = [];
    items = items.filter(function (row) { return D.unranked.indexOf(row.id) < 0; });
    items.forEach(function (row) {
      var v = row.values[col];
      if (v !== null && v !== undefined) shown.push(text(v, m));
    });
    if (shown.length < 2) return {};
    var unique = Array.from(new Set(shown)).sort(function (a, b) {
      return m[2] ? parseFloat(b) - parseFloat(a) : parseFloat(a) - parseFloat(b);
    });
    var out = {};
    items.forEach(function (row) {
      var v = row.values[col];
      if (v === null || v === undefined) return;
      var t = text(v, m);
      if (t === unique[0]) out[row.id] = "rankfirst";
      else if (shown.length > 2 && unique.length > 1 && t === unique[1]) out[row.id] = "ranksecond";
    });
    return out;
  }

  function header() {
    var groups = [], top = "<th></th>", low = '<th scope="col">Methods</th>';
    D.metrics.forEach(function (m) {
      var last = groups[groups.length - 1];
      if (last && last[0] === m[1]) last[1] += 1; else groups.push([m[1], 1]);
      low += "<th>" + m[0] + (m[2] ? "&uarr;" : "&darr;") + "</th>";
    });
    groups.forEach(function (g) { top += '<th colspan="' + g[1] + '">' + g[0] + "</th>"; });
    top += '<th colspan="2">Samples</th>';
    low += "<th>run</th><th>failed</th>";
    return "<thead><tr>" + top + "</tr><tr>" + low + "</tr></thead>";
  }

  function setup(figure) {
    var bench = D[figure.getAttribute("data-explorer")];
    if (!bench) return;
    var state = {};
    var controls = document.createElement("div");
    controls.className = "bb-controls";
    bench.menus.forEach(function (menu) {
      var label = document.createElement("label");
      label.appendChild(document.createTextNode(menu[1] + " "));
      var select = document.createElement("select");
      menu[2].forEach(function (opt) {
        var o = document.createElement("option");
        o.value = opt[0];
        o.innerHTML = opt[1];
        select.appendChild(o);
      });
      state[menu[0]] = menu[2][0][0];
      select.addEventListener("change", function () { state[menu[0]] = select.value; render(); });
      label.appendChild(select);
      controls.appendChild(label);
    });
    var status = document.createElement("p");
    status.className = "bb-status";
    status.setAttribute("role", "status");
    var scroll = figure.querySelector(".table-scroll");
    figure.insertBefore(controls, scroll);
    figure.insertBefore(status, scroll);
    figure.classList.add("bb-live");

    function render() {
      var key = bench.menus.map(function (menu) { return state[menu[0]]; }).join("|");
      var slice = bench.slices[key];
      if (!slice) {
        status.textContent = "This combination is not broken down in the results; set one of the menus to its first entry.";
        scroll.innerHTML = "";
        return;
      }
      var body = "", samples = 0;
      bench.groups.forEach(function (group) {
        var items = group[1].filter(function (id) { return slice[id]; }).map(function (id) {
          return { id: id, values: slice[id] };
        });
        if (!items.length) return;
        body += '<tr class="row-group"><th colspan="' + (D.metrics.length + 3) + '">' + group[0] + "</th></tr>";
        var marks = D.metrics.map(function (m, col) { return ranks(items, col, m); });
        items.forEach(function (row) {
          var cells = D.metrics.map(function (m, col) {
            var cls = marks[col][row.id];
            return "<td" + (cls ? ' class="' + cls + '"' : "") + ">" + text(row.values[col], m) + "</td>";
          }).join("");
          var n = row.values[D.metrics.length], f = row.values[D.metrics.length + 1];
          samples = Math.max(samples, n || 0);
          cells += "<td>" + (n === null ? "–" : n.toLocaleString("en-US")) + "</td><td>" +
                   (f === null ? "–" : f.toLocaleString("en-US")) + "</td>";
          var gray = D.unranked.indexOf(row.id) >= 0 ? ' class="refval"' : "";
          body += "<tr" + gray + '><th scope="row">' + D.methods[row.id] + "</th>" + cells + "</tr>";
        });
      });
      status.textContent = samples.toLocaleString("en-US") + " samples per method.";
      scroll.innerHTML = '<table class="booktabs bb-table">' + header() + "<tbody>" + body + "</tbody></table>";
    }
    render();
  }

  function init() {
    document.querySelectorAll("figure[data-explorer]").forEach(setup);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
