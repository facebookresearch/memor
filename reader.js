// The project guide is a margin index on wide screens and a drawer elsewhere.
// The same pre-built corpus powers the technical chapters. No network search.
(() => {
  const root = document.documentElement,
    guide = $("#guide"),
    toggle = $(".contents-toggle"),
    input = $("#lookup"),
    hits = $("#hits"),
    list = $("#sections"),
    curtain = $(".curtain"),
    scroll = $(".guide-scroll");
  const wide = matchMedia("(min-width: 1360px)");
  let expanded = false;
  function open(value, focus = false) {
    expanded = value;
    root.classList.toggle("guide-open", value);
    guide.inert = !value;
    toggle.setAttribute("aria-expanded", String(value));
    curtain.hidden = !value || wide.matches;
    if (focus) {
      input.focus({ preventScroll: true });
      input.select();
    }
  }
  wide.addEventListener("change", () => open(wide.matches));
  open(wide.matches);
  toggle.onclick = () => open(!expanded);
  document.querySelector(".quick").addEventListener("click", (e) => {
    if (!wide.matches && e.target.closest("a")) open(false);
  });
  curtain.onclick = () => open(false);
  $(".search-open").onclick = () => open(true, true);
  const links = $$('a[href^="#"]', list),
    targets = links.map((l) =>
      document.getElementById(l.getAttribute("href").slice(1)),
    );
  let last = -1,
    scheduled = false;
  function indicate() {
    scheduled = false;
    let n = 0;
    const threshold = Math.min(innerHeight * 0.33, 240);
    targets.forEach((e, i) => {
      if (e && e.getBoundingClientRect().top <= threshold) n = i;
    });
    if (scrollY + innerHeight >= root.scrollHeight - 3) n = links.length - 1;
    if (last !== n) {
      links[last]?.removeAttribute("aria-current");
      links[n].setAttribute("aria-current", "location");
      last = n;
      if (
        wide.matches &&
        expanded &&
        hits.hidden &&
        !guide.matches(":hover,:focus-within")
      ) {
        const r = links[n].getBoundingClientRect(),
          box = scroll.getBoundingClientRect();
        if (r.top < box.top || r.bottom > box.bottom)
          scroll.scrollTop += r.top - box.top - 90;
      }
    }
    $(".pace").style.transform =
      `scaleX(${Math.min(1, scrollY / Math.max(root.scrollHeight - innerHeight, 1))})`;
  }
  function request() {
    if (!scheduled) {
      scheduled = true;
      requestAnimationFrame(indicate);
    }
  }
  window.addEventListener("scroll", request, { passive: true });
  window.addEventListener("resize", request);
  indicate();
  const fold = (t) =>
    t
      .toLowerCase()
      .replaceAll("ω", "omega")
      .replaceAll("π", "pi")
      .normalize("NFKD")
      .replace(/\p{M}/gu, "")
      .replace(/[^a-z0-9]+/g, " ")
      .trim();
  const records = [];
  function record(title, where, href, body = "", button = null) {
    records.push({
      title,
      where,
      href,
      body,
      button,
      label: fold(title),
      search: fold([title, where, body].join(" ")),
    });
  }
  links.forEach((l, i) => {
    const t = targets[i];
    if (!t) return;
    record(
      l.textContent.replace(/^0\d/, "").trim(),
      "Project",
      l.getAttribute("href"),
      (t.querySelector(".bodycopy")?.textContent || "") +
        " " +
        (t.querySelector("h2,h3")?.textContent || ""),
    );
  });
  record(
    "Contributions",
    "Authors",
    "#people",
    $("#people").textContent + " roles credits meme formal author",
    "#credits",
  );
  record(
    "Table 1 · Model comparison",
    "Method",
    "#table-one",
    $("#table-one").textContent,
  );
  record(
    "Figure 2 · Flexible memory encoding and decoding",
    "Method",
    "#method",
    "queries unordered memory tokens cross attention decoder",
  );
  record(
    "Navigation · Full airport route",
    "Explore in 3D",
    "#memory",
    "Figure 1 six chained plans rollout goal navigation",
    "[data-layer=path]",
  );
  record(
    "Meme gallery",
    "Author contributions",
    "memes.html",
    "Authors, team GIFs, credits",
  );
  record(
    "Formal statement",
    "Author contributions",
    "contributions.html",
    "Authors, roles, research",
  );
  record("Memeor", "Short films", "#memeor", "Meme videos");
  record(
    "6B results vs. baselines",
    "Results and scaling",
    "#results",
    $("#results").textContent,
  );
  record(
    "1B scaling study",
    "Results and scaling",
    "#scaling-study",
    "five checkpoints transfer scaling study",
  );
  for (const q of $$("[data-cut]"))
    record(
      $(".cut-title", q).textContent,
      q
        .closest(".film-cuts")
        .getAttribute("aria-label")
        .replace(/ film chapters$/, "") +
        " · " +
        $(".cut-time", q).textContent,
      "#" + q.id,
      $(".cut-context", q).textContent,
      "#" + q.id,
    );
  for (const option of $$("[data-clip]"))
    record(
      option.textContent,
      "Tasks",
      "#" + option.closest("article").id,
      option.dataset.clip +
        " " +
        (option.dataset.clip === "splatting" ? "3dgs gaussian splatting" : ""),
      "[data-clip=" + option.dataset.clip + "]",
    );
  for (const a of $$(".reel,.research-group a,.extras .more-paper"))
    record(
      (a.querySelector("strong,h3") || a).textContent.trim(),
      a.classList.contains("reel")
        ? "Memeor"
        : a.closest(".study-index")
          ? "Interactive"
          : "Supplement",
      a.dataset.short ? "#memeor" : a.getAttribute("href"),
      a.textContent,
      a.dataset.short ? "#" + a.id : null,
    );
  record(
    "3D Gaussian splatting · 161, 9 or 3 views",
    "Beyond the main tasks",
    "beyond.html#splats",
    "3DGS Garden inputs reference splats",
  );
  record(
    "Locomotion · Forget-Me-Not",
    "Beyond the main tasks",
    "beyond.html#steps",
    "humanoid robot G1 proprioception controller",
  );
  record(
    "3D object tracking · ProprioTrack3R",
    "Beyond the main tasks",
    "beyond.html#object",
    "manipulation proprioception humanoid point-cloud features memory tokens RGB ego camera basket",
  );
  for (const s of window.MEMOR_SEARCH || [])
    if (s.u && !s.u.includes("qualitative/") && !s.u.includes("://"))
      record(s.t, s.p, "supplement/" + s.u, s.x);
  function search() {
    const text = fold(input.value),
      terms = text.split(" ");
    list.hidden = !!text;
    hits.hidden = !text;
    scroll.scrollTop = 0;
    const box = $("div", hits);
    box.replaceChildren();
    if (!text) return;
    function score(r) {
      return (
        (r.label === text ? 100 : 0) +
        (r.label.includes(text) ? 40 : 0) +
        (r.label.startsWith(text) ? 10 : 0) +
        terms.filter((t) => r.label.includes(t)).length * 3 +
        (r.search.includes(text) ? 2 : 0)
      );
    }
    const seen = new Set();
    const results = records
      .filter((r) => terms.every((term) => r.search.includes(term)))
      .sort((a, b) => score(b) - score(a))
      .filter((r) => {
        const id = r.href + (r.button || "");
        if (seen.has(id)) return false;
        seen.add(id);
        return true;
      });
    $("[role=status]", hits).textContent = results.length
      ? `${results.length} result${results.length === 1 ? "" : "s"}`
      : "No matches. Try “tracking” or “scale”.";
    for (const item of results) {
      const a = document.createElement("a");
      a.href = item.href;
      a.className = "result";
      if (item.button) a.dataset.control = item.button;
      const cap = document.createElement("span");
      cap.textContent = item.where;
      const label = document.createElement("strong");
      label.textContent = item.title;
      a.append(cap, label);
      box.append(a);
    }
  }
  input.oninput = search;
  function clear() {
    input.value = "";
    search();
  }
  document.addEventListener("keydown", (e) => {
    if (document.querySelector("dialog[open]")) return;
    if (
      (e.key === "/" &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        !e.target.matches("input,textarea,[contenteditable]")) ||
      ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k")
    ) {
      e.preventDefault();
      open(true, true);
      return;
    }
    if (e.key === "Escape" && expanded) {
      if (input.value) {
        clear();
        input.focus();
      } else {
        open(false);
        toggle.focus();
      }
      return;
    }
    if (!guide.contains(e.target)) return;
    const items = hits.hidden ? links : $$("a", hits);
    if (!items.length) return;
    if (["ArrowDown", "ArrowUp"].includes(e.key)) {
      e.preventDefault();
      const i = items.indexOf(e.target);
      (e.key === "ArrowDown"
        ? items[(i + 1) % items.length]
        : items[i - 1] || input
      ).focus();
    }
    if (e.key === "Enter" && e.target === input) {
      e.preventDefault();
      items[0].click();
    }
  });
  guide.addEventListener("click", (e) => {
    const a = e.target.closest("a");
    if (!a) return;
    let href = a.getAttribute("href");
    if (!wide.matches) open(false);
    if (!href.startsWith("#")) return;
    const target = document.getElementById(href.slice(1));
    if (!target) return;
    e.preventDefault();
    if (target.tagName === "DETAILS") target.open = true;
    if (!hits.hidden) clear();
    input.blur();
    if (location.hash !== href) location.hash = href;
    target.scrollIntoView({
      block: "start",
      behavior: a.dataset.control ? "instant" : "auto",
    });
    if (a.dataset.control) {
      const btn = $(a.dataset.control);
      btn?.click();
      if (
        !btn?.hasAttribute("data-cut") &&
        !document.querySelector("dialog[open]")
      )
        btn?.focus({ preventScroll: true });
    } else {
      target.tabIndex = -1;
      target.focus({ preventScroll: true });
    }
  });
  if (location.hash === "#table-one") $("#table-one").open = true;
})();
