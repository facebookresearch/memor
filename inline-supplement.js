// The parent owns navigation and scrolling. A fresh frame per chapter keeps
// the studies' scripts isolated without adding subframe history entries.
(() => {
  "use strict";
  const index = document.getElementById("supplement");
  if (!index || !/^https?:$/.test(location.protocol) || !window.ResizeObserver)
    return;
  const base = new URL("supplement/", document.baseURI);
  const rail = document.querySelector("#guide .rail-more");
  const chapters = new Map();
  for (const a of document.querySelectorAll(
    "#supplement a[href], #guide a[href]",
  )) {
    const url = new URL(a.href);
    if (!url.href.startsWith(base.href)) continue;
    const match = /^([a-z0-9-]+)\.html$/.exec(
      url.pathname.slice(base.pathname.length),
    );
    if (match) chapters.set(match[1], a);
  }
  const host = document.createElement("section");
  host.className = "wrap chapter-reader";
  host.setAttribute("aria-label", "Supplement reader");
  host.hidden = true;
  host.innerHTML = `<div class="chapter-actions">
    <a href="#supplement" aria-label="Close chapter and return to supplement index"><svg aria-hidden="true"><use href="#arrow"/></svg>Back to index</a>
    <a target="_blank" rel="noopener">Open in new tab<svg aria-hidden="true"><use href="#out"/></svg></a>
  </div><p role="status"></p>`;
  const [back, direct] = host.querySelectorAll("a");
  const status = host.querySelector("[role=status]");
  const actions = back.parentElement;
  const title = document.title;
  const bar = document.querySelector(".bar");
  const lookup = document.getElementById("lookup");
  const sectionLinks = document.createElement("div");
  sectionLinks.className = "chapter-sections";
  index.after(host);
  let current, frame, observer, active, wasOpen, lastHash, pinned;
  const scroller = rail?.closest(".guide-scroll");
  function showActive() {
    if (!active || !scroller?.clientHeight) return;
    const offset =
      active.getBoundingClientRect().top - scroller.getBoundingClientRect().top;
    if (offset < 0 || offset > scroller.clientHeight / 2)
      scroller.scrollTop += offset - 48;
  }

  function parse(hash) {
    const match = /^#supplement\/([a-z0-9-]+)(?:\/([^/]+))?$/.exec(hash);
    if (!match || !chapters.has(match[1])) return null;
    try {
      return { slug: match[1], id: decodeURIComponent(match[2] || "") };
    } catch {
      return null;
    }
  }
  function path(slug, id) {
    return "#supplement/" + slug + (id ? "/" + encodeURIComponent(id) : "");
  }
  function clearFrame() {
    pinned = null;
    observer?.disconnect();
    observer = null;
    frame?.remove();
    frame = null;
    sectionLinks.remove();
    sectionLinks.replaceChildren();
    active?.removeAttribute("aria-current");
    active = null;
  }
  function jump(node, offset = 0) {
    window.scrollBy({
      top: node.getBoundingClientRect().top + offset - bar.offsetHeight,
      behavior: "instant",
    });
  }
  function size() {
    // Measure natural body height, not documentElement.scrollHeight (which
    // cannot shrink below the previous iframe viewport when details close).
    const height = Math.ceil(
      frame.contentDocument.body.getBoundingClientRect().height,
    );
    if (height !== frame.offsetHeight) frame.style.height = height + "px";
  }
  function reveal() {
    const doc = frame.contentDocument;
    const target = current.id && doc.getElementById(current.id);
    for (let el = target; el; el = el.parentElement) {
      if (el.tagName === "DETAILS") el.open = true;
    }
    size();
    const focus = target || doc.querySelector("main");
    if (!focus.hasAttribute("tabindex") && focus.tabIndex < 0)
      focus.tabIndex = -1;
    focus.focus({ preventScroll: true });
    if (target)
      jump(
        frame,
        target.getBoundingClientRect().top - actions.offsetHeight - 12,
      );
    else jump(host);
    pinned = target ? { target, y: scrollY } : null;
  }
  function ready(el) {
    if (el !== frame || observer) return;
    const doc = el.contentDocument;
    if (!doc?.querySelector("main#content, main.home-page")) {
      status.textContent =
        "Unable to load this chapter here. Open it in a new tab.";
      el.remove();
      frame = null;
      return;
    }
    document.title = el.title = doc.title;
    doc.addEventListener("click", follow);
    doc.addEventListener("keydown", (e) => {
      if (
        e.defaultPrevented ||
        e.target.closest("input,textarea,select,[contenteditable]")
      )
        return;
      if (
        (e.key === "/" && !e.altKey && !e.metaKey && !e.ctrlKey) ||
        ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k")
      ) {
        e.preventDefault();
        document.querySelector(".search-open").click();
      }
    });
    if (active) {
      for (const link of doc.querySelectorAll(
        '.toc .current + ol a[href^="#"]',
      )) {
        const a = document.createElement("a");
        a.href = link.href;
        a.textContent = link.textContent;
        sectionLinks.append(a);
      }
      if (sectionLinks.childElementCount) active.after(sectionLinks);
    }
    status.textContent = "";
    el.style.visibility = "visible";
    observer = new ResizeObserver(() => {
      if (el !== frame) return;
      size();
      // Late images, fonts and charts can move the requested section. Stop
      // correcting it as soon as the reader scrolls or closes a disclosure.
      if (
        !pinned ||
        scrollY !== pinned.y ||
        !pinned.target.getClientRects().length
      ) {
        pinned = null;
        return;
      }
      jump(
        el,
        pinned.target.getBoundingClientRect().top - actions.offsetHeight - 12,
      );
      pinned.y = scrollY;
    });
    observer.observe(doc.body);
    reveal();
    requestAnimationFrame(showActive);
  }
  function render() {
    lastHash = location.hash;
    const next = parse(lastHash);
    if (!next) {
      if (!current) return;
      clearFrame();
      current = null;
      host.hidden = true;
      document.title = title;
      if (rail) rail.open = wasOpen;
      return;
    }
    if (!current && rail) wasOpen = rail.open;
    const reuse = frame && current?.slug === next.slug;
    current = next;
    const url = new URL(next.slug + ".html", base);
    direct.href = url.href + (next.id ? "#" + encodeURIComponent(next.id) : "");
    if (reuse) {
      if (observer) reveal();
      return;
    }
    clearFrame();
    host.hidden = false;
    status.textContent = "Loading chapter…";
    active =
      rail && [...rail.querySelectorAll("a")].find((a) => a.href === url.href);
    if (active) {
      rail.open = true;
      active.setAttribute("aria-current", "page");
    }
    const el = (frame = document.createElement("iframe"));
    el.title = active?.textContent || "Supplement contents";
    el.dataset.memorChapter = "";
    el.allowFullscreen = true;
    el.style.visibility = "hidden";
    el.src = url.href;
    el.addEventListener("chapter-ready", () => ready(el), { once: true });
    el.addEventListener("load", () => ready(el), { once: true });
    host.append(el);
    jump(host);
  }
  function navigate(hash) {
    if (location.hash !== hash) history.pushState(null, "", hash);
    render();
  }
  function follow(e) {
    const a = e.target.closest?.("a[href]");
    if (
      !a ||
      e.defaultPrevented ||
      e.button !== 0 ||
      e.altKey ||
      e.ctrlKey ||
      e.shiftKey ||
      e.metaKey ||
      a.hasAttribute("download") ||
      (a.target && a.target !== "_self")
    )
      return;
    const url = new URL(a.href);
    if (url.href.startsWith(base.href) && !url.search) {
      const slug = url.pathname
        .slice(base.pathname.length)
        .replace(/\.html$/, "");
      if (chapters.has(slug) && url.pathname.endsWith(".html")) {
        let id;
        try {
          id = decodeURIComponent(url.hash.slice(1));
        } catch {
          return;
        }
        e.preventDefault();
        if (lookup?.value) {
          lookup.value = "";
          lookup.dispatchEvent(new Event("input"));
        }
        navigate(path(slug, id));
        return;
      }
    }
    if (a.ownerDocument !== document) {
      // Files, offsite references and links back to the project must not
      // replace the framed document or create a second scroll history.
      a.target = "_top";
    } else if (a === back) {
      e.preventDefault();
      navigate("#supplement");
      index.tabIndex = -1;
      index.focus({ preventScroll: true });
      jump(index);
    }
  }
  document.addEventListener("click", follow);
  addEventListener("popstate", render);
  addEventListener("hashchange", () => {
    if (location.hash !== lastHash) render();
  });
  render();
})();
