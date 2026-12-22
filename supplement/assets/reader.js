(() => {
  'use strict';
  const root = document.documentElement;
  if (root.classList.contains('embedded')) {
    // Don't wait for below-the-fold images to hand scrolling to the parent.
    document.addEventListener('DOMContentLoaded', () => {
      window.frameElement?.dispatchEvent(new Event('chapter-ready'));
    }, { once: true });
  } else {
    const guide = document.getElementById('guide');
    const toggle = document.querySelector('.contents-toggle');
    const curtain = document.querySelector('.curtain');
    const input = guide.querySelector('input');
    const wide = matchMedia('(min-width: 1360px)');
    root.classList.add('enhanced');
    // Standalone chapters list research links, not the main page sections.
    // Mirror the complete header group inside the compact drawer. Embedded
    // chapters use the parent page's existing table of contents instead.
    const sections = document.createElement('nav');
    sections.className = 'project-sections';
    sections.setAttribute('aria-label', 'Project sections');
    for (const link of document.querySelectorAll('.bar .quick a, .bar .supplement-link')) {
      sections.append(link.cloneNode(true));
    }
    guide.querySelector('.guide-list').prepend(sections);
    function open(value) {
      root.classList.toggle('guide-open', value);
      guide.inert = !value;
      toggle.setAttribute('aria-expanded', String(value));
      curtain.hidden = !value || wide.matches;
    }
    open(wide.matches);
    wide.addEventListener('change', () => open(wide.matches));
    toggle.onclick = () => open(guide.inert);
    curtain.onclick = () => open(false);
    const find = document.querySelector('.search-open');
    find.onclick = () => {
      open(true);
      input.focus({ preventScroll: true });
      input.select();
    };
    guide.addEventListener('click', (e) => {
      if (!wide.matches && e.target.closest('a')) open(false);
    });
    document.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        find.click();
      } else if (e.key === 'Escape' && !guide.inert) {
        if (input.value) {
          input.value = '';
          input.dispatchEvent(new Event('input'));
          input.focus();
        } else {
          open(false);
          toggle.focus();
        }
      }
    });
    const pace = document.querySelector('.pace');
    const progress = () => {
      const end = Math.max(1, root.scrollHeight - innerHeight);
      pace.style.transform = `scaleX(${Math.min(1, Math.max(0, scrollY / end))})`;
    };
    addEventListener('scroll', progress, { passive: true });
    addEventListener('resize', progress);
    progress();
  }

  const figure = document.querySelector("#fig-nav-demo");
  if (!figure) return;
  const clips = Array.from(figure.querySelectorAll(".demo-clip"));
  const bar = document.createElement("div");
  const status = document.createElement("p");
  bar.className = "demo-bar";
  status.setAttribute("role", "status");
  figure.prepend(bar);
  figure.querySelector(".demo-clips").after(status);
  let { home, mode } = clips[0].dataset;
  let rate = 1;
  let current;
  let cancelPending;

  function buttons(title, labels, select) {
    const group = document.createElement("div");
    group.className = "demo-group";
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", title);
    const label = document.createElement("span");
    label.className = "demo-title";
    label.textContent = title;
    group.append(label);
    labels.forEach((value, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = value;
      button.setAttribute("aria-pressed", String(index === 0));
      button.addEventListener("click", () => {
        group
          .querySelector('[aria-pressed="true"]')
          .setAttribute("aria-pressed", "false");
        button.setAttribute("aria-pressed", "true");
        select(value);
      });
      group.append(button);
    });
    bar.append(group);
  }

  function applyRate() {
    current.defaultPlaybackRate = rate;
    current.playbackRate = rate;
  }

  // Sources are static. If a host swaps a relative URL for a blob while the
  // first play is pending, resume just that request, never a later user pause.
  function start(video) {
    const request = new AbortController();
    const signal = request.signal;
    const play = () => {
      if (signal.aborted || !video.paused) return;
      video.play().catch((error) => {
        if (!signal.aborted && error.name === "NotAllowedError") {
          status.textContent = "Press Play in the video controls to start.";
          request.abort();
        }
      });
    };
    const observer = new MutationObserver(() => {
      if (video.src.startsWith("blob:")) play();
    });
    observer.observe(video, { attributes: true, attributeFilter: ["src"] });
    signal.addEventListener("abort", () => observer.disconnect(), {
      once: true,
    });
    cancelPending = () => request.abort();
    video.addEventListener("loadedmetadata", play, { signal });
    video.addEventListener("playing", cancelPending, { signal });
    play();
  }

  function show(play = true) {
    cancelPending?.();
    for (const clip of clips) {
      const video = clip.querySelector("video");
      clip.hidden = clip.dataset.home !== home || clip.dataset.mode !== mode;
      if (!clip.hidden) {
        current = video;
        if (video.dataset.source) {
          video.src = video.dataset.source;
          delete video.dataset.source;
        }
      } else {
        video.pause();
        // Cancel paused HTTP streams instead of exhausting the browser's
        // connection pool on static servers that do not handle byte ranges.
        if (
          video.currentSrc.startsWith("http") &&
          video.hasAttribute("src") &&
          (video.readyState > 0 || video.networkState === video.NETWORK_LOADING)
        ) {
          video.dataset.source = video.getAttribute("src");
          video.dataset.resume = String(video.currentTime);
          video.removeAttribute("src");
          video.load();
        }
      }
    }
    status.textContent = "";
    applyRate();
    if (play) start(current);
  }

  for (const clip of clips) {
    const video = clip.querySelector("video");
    video.addEventListener("loadedmetadata", () => {
      if (current !== video) return;
      const resume = Number(video.dataset.resume);
      if (resume > 0 && resume < video.duration) video.currentTime = resume;
      delete video.dataset.resume;
      applyRate();
    });
    video.addEventListener("playing", () => {
      if (current === video) status.textContent = "";
      else video.pause();
    });
    video.addEventListener("error", () => {
      if (current === video)
        status.textContent =
          "This recording could not be loaded. Try another home or reload the page.";
    });
  }
  const values = (key) => [...new Set(clips.map((clip) => clip.dataset[key]))];
  buttons("Home", values("home"), (value) => {
    home = value;
    show();
  });
  buttons("Route guidance", values("mode"), (value) => {
    mode = value;
    show();
  });
  buttons("Speed", ["1×", "2×", "4×"], (value) => {
    rate = parseFloat(value);
    applyRate();
  });
  figure.classList.add("demo-js");
  show(false);
})();
