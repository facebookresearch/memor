(function () {
  "use strict";

  var links = Array.prototype.slice.call(document.querySelectorAll("aside.toc a.current + ol a[href^='#']"));
  var targets = links.map(function (a) { return document.getElementById(a.getAttribute("href").slice(1)); });
  function spy() {
    var line = window.innerHeight * 0.25, active = -1;
    targets.forEach(function (t, i) { if (t && t.getBoundingClientRect().top <= line) active = i; });
    links.forEach(function (a, i) { a.classList.toggle("active", i === active); });
  }
  if (links.length) {
    var pending = false;
    window.addEventListener("scroll", function () {
      if (pending) return;
      pending = true;
      window.requestAnimationFrame(function () { pending = false; spy(); });
    }, { passive: true });
    spy();
  }

  var card = null, hideTimer = null;
  function show(a) {
    var item = document.getElementById(a.getAttribute("href").slice(1));
    if (!item) return;
    clearTimeout(hideTimer);
    if (!card) {
      card = document.createElement("div");
      card.className = "cite-card";
      card.setAttribute("role", "tooltip");
      card.addEventListener("mouseenter", function () { clearTimeout(hideTimer); });
      card.addEventListener("mouseleave", hide);
      document.body.appendChild(card);
    }
    card.innerHTML = item.innerHTML;
    card.style.display = "block";
    var r = a.getBoundingClientRect(), w = Math.min(460, window.innerWidth - 24);
    card.style.width = w + "px";
    var left = Math.max(12, Math.min(r.left + window.scrollX, window.scrollX + window.innerWidth - w - 12));
    card.style.left = left + "px";
    card.style.top = (r.bottom + window.scrollY + 8) + "px";
  }
  function hide() {
    hideTimer = setTimeout(function () { if (card) card.style.display = "none"; }, 150);
  }
  Array.prototype.forEach.call(document.querySelectorAll("a.cite"), function (a) {
    a.addEventListener("mouseenter", function () { show(a); });
    a.addEventListener("mouseleave", hide);
    a.addEventListener("focus", function () { show(a); });
    a.addEventListener("blur", hide);
  });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape" && card) card.style.display = "none"; });

  var tip = null;
  function showTip(mark, x, y) {
    var parts = mark.getAttribute("data-tip").split("|");
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "chart-tip";
      tip.setAttribute("role", "status");
      document.body.appendChild(tip);
    }
    tip.textContent = "";
    var strong = document.createElement("strong");
    strong.textContent = parts[0];
    var label = document.createElement("span");
    label.textContent = parts[1] || "";
    tip.appendChild(strong);
    tip.appendChild(label);
    tip.style.display = "block";
    var w = tip.offsetWidth;
    tip.style.left = Math.max(8, Math.min(x + 12, window.scrollX + window.innerWidth - w - 8)) + "px";
    tip.style.top = (y + 14) + "px";
  }
  function hideTip() { if (tip) tip.style.display = "none"; }
  Array.prototype.forEach.call(document.querySelectorAll("svg.chart [data-tip]"), function (mark) {
    mark.addEventListener("pointermove", function (e) { showTip(mark, e.pageX, e.pageY); });
    mark.addEventListener("pointerleave", hideTip);
    mark.addEventListener("focus", function () {
      var r = mark.getBoundingClientRect();
      showTip(mark, r.left + window.scrollX + r.width / 2, r.bottom + window.scrollY);
    });
    mark.addEventListener("blur", hideTip);
  });
})();
