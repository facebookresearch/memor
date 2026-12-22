"use strict";
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
$("#credits").onclick = () => $("#people-dialog").showModal();
$("#cite").onclick = () => {
  $(".feedback").textContent = "";
  $("#citation").showModal();
};
$("#copy-cite").onclick = async () => {
  const pre = $("#citation pre");
  let ok = false;
  try {
    await navigator.clipboard.writeText(pre.textContent);
    ok = true;
  } catch {
    const r = document.createRange();
    r.selectNodeContents(pre);
    const s = getSelection();
    s.removeAllRanges();
    s.addRange(r);
    try {
      ok = document.execCommand("copy");
    } catch {}
    if (ok) s.removeAllRanges();
  }
  $(".feedback").textContent = ok
    ? "Copied to clipboard."
    : "Citation selected. Use your device’s Copy command.";
};
for (const d of $$("dialog")) {
  function dismiss() {
    if (d !== screenDialog || reduced.matches || !d.animate) return d.close();
    if (d.classList.contains("leaving")) return;
    cancelStart(player);
    player.pause();
    d.classList.add("leaving");
    const exit = d.animate(
      [
        { opacity: 1, transform: "none" },
        { opacity: 0, transform: "translateY(8px) scale(.985)" },
      ],
      { duration: 155, easing: "ease-in", fill: "forwards" },
    );
    exit.finished.then(
      () => {
        d.close();
        exit.cancel();
        d.classList.remove("leaving");
      },
      () => d.classList.remove("leaving"),
    );
  }
  $(".dismiss", d).onclick = dismiss;
  d.addEventListener("cancel", (e) => {
    if (d === screenDialog) {
      e.preventDefault();
      dismiss();
    }
  });
  d.addEventListener("click", (e) => {
    const r = d.getBoundingClientRect();
    if (
      e.target === d &&
      (e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom)
    )
      dismiss();
  });
}

// Use the original opening once, then a shorter close-and-open gesture. Never
// loop or preload the overview itself. Repeating the idle clip reuses its source.
const blink = $(".blink"),
  eye = $(".eye"),
  screenDialog = $(".screen"),
  player = $(".screen video");
let firstLook = !location.hash && scrollY < 90,
  eyeVisible = false,
  overviewPlayed = false,
  idleReady = false,
  eyeTimer = 0;
blink.muted = true;
function canBlink() {
  return (
    !overviewPlayed &&
    eyeVisible &&
    !document.hidden &&
    !reduced.matches &&
    !navigator.connection?.saveData &&
    !document.querySelector("dialog[open]")
  );
}
function restEye() {
  clearTimeout(eyeTimer);
  eyeTimer = 0;
  cancelStart(blink);
  blink.pause();
  blink.classList.remove("active");
}
function animateEye() {
  eyeTimer = 0;
  if (!canBlink()) return;
  if (firstLook) {
    firstLook = false;
    playFilm(blink, "blink");
  } else if (!idleReady) {
    idleReady = true;
    playFilm(blink, "idle-blink");
  } else {
    blink.currentTime = 0;
    blink.play().catch(restEye);
  }
}
function scheduleEye() {
  if (!canBlink()) return restEye();
  if (eyeTimer || !blink.paused || blink.hasAttribute("aria-busy")) return;
  if (firstLook) animateEye();
  else eyeTimer = setTimeout(animateEye, 4000 + Math.random() * 3000);
}
blink.onplaying = () => {
  if (canBlink()) blink.classList.add("active");
  else restEye();
};
blink.onended = () => {
  blink.classList.remove("active");
  scheduleEye();
};
blink.onerror = restEye;
if ("IntersectionObserver" in window) {
  const observer = new IntersectionObserver(
    ([entry]) => {
      eyeVisible = entry.isIntersecting && entry.intersectionRatio >= 0.15;
      scheduleEye();
    },
    { threshold: [0, 0.15] },
  );
  observer.observe(eye);
} else {
  eyeVisible = true;
  scheduleEye();
}
document.addEventListener("visibilitychange", scheduleEye);
reduced.addEventListener?.("change", scheduleEye);
for (const d of $$("dialog")) d.addEventListener("close", scheduleEye);
// The eye is the poster. Only replace it with a player in the page when
// requested; only the Memeor shorts use the screening dialog.
const feature = $("#overview-film"),
  inline = $(".inline-overview"),
  full = $("#overview-full"),
  hd = $("#overview-hd"),
  statusLine = $(".inline-status");
function updateFullscreen() {
  full.hidden =
    !(document.fullscreenEnabled && feature.requestFullscreen) &&
    !feature.webkitSupportsFullscreen;
}
feature.addEventListener("loadedmetadata", updateFullscreen);
feature.addEventListener("playing", () => {
  overviewPlayed = true;
  restEye();
  statusLine.textContent = "";
});
feature.addEventListener("canplay", () => {
  statusLine.textContent = "";
});
feature.addEventListener("error", () => {
  statusLine.textContent = "Playback unavailable.";
  hd.hidden = false;
});
full.onclick = async () => {
  try {
    if (document.fullscreenEnabled && feature.requestFullscreen)
      await feature.requestFullscreen();
    else if (feature.webkitEnterFullscreen) feature.webkitEnterFullscreen();
  } catch {
    statusLine.textContent = "Use the video controls for fullscreen.";
    hd.hidden = false;
  }
};
eye.addEventListener("click", (e) => {
  if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  restEye();
  pauseOthers(feature);
  eye.hidden = true;
  inline.hidden = false;
  addCaptions(feature, "#overview-captions");
  updateFullscreen();
  hd.hidden = !hasSmallFilm("overview");
  statusLine.textContent = "Loading overview…";
  playFilm(feature, "overview");
  feature.focus({ preventScroll: true });
  const bounds = inline.getBoundingClientRect();
  if (bounds.bottom > innerHeight || bounds.top < $(".bar").offsetHeight)
    inline.scrollIntoView({ block: "center", behavior: "instant" });
});
function addCaptions(video, source) {
  const track = document.createElement("track");
  Object.assign(track, {
    kind: "captions",
    label: "English",
    srclang: "en",
    src:
      "data:text/vtt;charset=utf-8," +
      encodeURIComponent($(source).content.textContent),
  });
  video.append(track);
}
// Research footage stays alongside its explanation. Only the short films
// take over the window. Both use native video controls (including fullscreen).
const errorMsg = $(".video-error");
const researchVideos = [];
for (const link of $$("[data-film]")) {
  const id = link.dataset.film;
  const region = document.getElementById(link.getAttribute("aria-controls"));
  const video = $("video", region);
  const original = $("[data-original]", region);
  const failure = $("[role=status]", region);
  const hide = $("[data-hide-film]", region);
  researchVideos.push(video);
  link.addEventListener("click", (e) => {
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    pauseOthers(video);
    link.hidden = true;
    region.hidden = false;
    original.hidden = !hasSmallFilm(id);
    failure.textContent = "";
    playFilm(video, id);
    video.focus({ preventScroll: true });
    const bounds = region.getBoundingClientRect();
    if (bounds.bottom > innerHeight || bounds.top < $(".bar").offsetHeight)
      region.scrollIntoView({ behavior: "instant", block: "nearest" });
  });
  if (hide)
    hide.onclick = () => {
      if (video.readyState)
        video.dataset.resume = String(video.ended ? 0 : video.currentTime);
      releaseFilm(video);
      region.hidden = true;
      link.hidden = false;
      link.focus({ preventScroll: true });
    };
  video.onerror = () => {
    if (video.hasAttribute("src")) {
      original.hidden = false;
      failure.textContent = "Playback unavailable.";
    }
  };
}
const shorts = $$(".programme .reel");
function showShort(link) {
  const id = link.dataset.short;
  $(".parody-label", screenDialog).hidden = ![
    "ring",
    "avatar",
    "launch",
  ].includes(id);
  restEye();
  pauseOthers(player);
  const title = $("h3", link).textContent;
  $("#screen-title").textContent = title;
  const original = $(".original-film", screenDialog);
  original.href = link.getAttribute("href");
  original.hidden = !hasSmallFilm(id);
  $("a", errorMsg).href = link.getAttribute("href");
  errorMsg.hidden = true;
  player.dataset.film = id;
  player.poster = $("img", link).getAttribute("src");
  player.setAttribute("aria-label", title);
  player.replaceChildren();
  if (id === "launch") addCaptions(player, "#launch-captions");
  if (!screenDialog.open) screenDialog.showModal();
  playFilm(player, id);
  player.focus({ preventScroll: true });
}
for (const link of shorts) {
  link.addEventListener("click", (e) => {
    if (
      e.ctrlKey ||
      e.metaKey ||
      e.shiftKey ||
      e.altKey ||
      !screenDialog.showModal
    )
      return;
    e.preventDefault();
    showShort(link);
  });
}
player.onerror = () => {
  if (screenDialog.open && player.hasAttribute("src")) errorMsg.hidden = false;
};
screenDialog.addEventListener("close", () => {
  if (screenDialog.open) return;
  $(".parody-label", screenDialog).hidden = true;
  releaseFilm(player);
  player.replaceChildren();
});
// A saved, pre-inline screening URL still lands on the chosen short.
const incoming = shorts.find((link) => "#" + link.id === location.hash);
if (incoming && screenDialog.showModal) {
  incoming.scrollIntoView({ block: "center", behavior: "instant" });
  incoming.focus({ preventScroll: true });
  showShort(incoming);
}
// Each family of films has a permanent URL and its own selection. Load only on play.
function pauseOthers(current) {
  if (current !== feature && !inline.hidden) {
    cancelStart(feature);
    feature.pause();
  }
  for (const video of researchVideos) {
    if (
      video === current ||
      (!video.hasAttribute("src") && !video.hasAttribute("aria-busy"))
    )
      continue;
    cancelStart(video);
    video.pause();
  }
  // Release the previous decoder and HTTP connection, including on range-less hosts.
  for (const v of $$(".still-frame video:not([hidden])")) {
    if (v === current) continue;
    if (v.readyState) v.dataset.resume = v.ended ? "0" : String(v.currentTime);
    releaseFilm(v);
    v.hidden = true;
    const original = v.parentElement.querySelector(".hd-task");
    if (original) original.hidden = true;
    $("[data-movie]", v.parentElement).hidden = false;
  }
}
document.addEventListener(
  "play",
  (e) => {
    if (e.target !== blink && !e.target.paused) pauseOthers(e.target);
  },
  true,
);
for (const story of $$(".story")) {
  const variants = $$("[data-clip]", story);
  for (const b of variants) {
    b.onclick = () => {
      const key = b.dataset.clip;
      variants.forEach((option) =>
        option.setAttribute("aria-pressed", option === b),
      );
      for (const item of $$(".still-frame", story)) {
        item.hidden = item.id !== "clip-" + key;
        if (item.hidden && !$("video", item).hidden) pauseOthers();
      }
    };
  }
  for (const a of $$("[data-movie]", story)) {
    const video = $("video", a.parentElement);
    const failure = $(".failed-clip", a.parentElement);
    video.onerror = () => {
      video.hidden = true;
      a.hidden = false;
      failure.hidden = false;
    };
    a.onclick = (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return;
      e.preventDefault();
      pauseOthers();
      failure.hidden = true;
      video.poster = $("img", a).src;
      const original = a.parentElement.querySelector(".hd-task");
      if (original) original.hidden = !hasSmallFilm(a.dataset.movie);
      a.hidden = true;
      video.hidden = false;
      playFilm(video, a.dataset.movie);
      video.focus({ preventScroll: true });
    };
  }
}

// Shared linear x-axis. Each instrument is drawn directly in its own reported units.
const { metrics, images } = study,
  slider = $("#checkpoint");
const xx = images.map(
  (m) => (100 * (m - images[0])) / (images.at(-1) - images[0]),
);
const closest = (x) =>
  xx.reduce(
    (best, val, i) => (Math.abs(x - val) < Math.abs(x - xx[best]) ? i : best),
    0,
  );
const rows = metrics.map(
  ([img, name, unit, arrow, color, precision, values]) => {
    const lo = Math.min(...values),
      hi = Math.max(...values);
    const yy = values.map((v) => 100 - ((v - lo) / (hi - lo || 1)) * 100);
    const row = document.createElement("div");
    row.className = "metric";
    row.style.setProperty("--accent", color);
    row.innerHTML = `<div class="name"><img loading="lazy" alt="" src="images/${img}.webp"><div><b>${name}</b><small>${unit}</small></div></div>
    <div class="plot">${xx.map((x) => `<span class="guide" style="--x:${x}%"></span>`).join("")}
    <svg viewBox="0 0 100 100" preserveAspectRatio="none"><polyline points="${xx.map((x, i) => x + "," + yy[i]).join(" ")}"/></svg>
    ${xx.map((x, i) => `<i style="--x:${x}%;--y:${21 + 0.58 * yy[i]}%"></i>`).join("")}</div>
    <div class="value"><bdi></bdi><span>${arrow}</span></div>`;
    $(".chart").append(row);
    const plot = $(".plot", row);
    function inspect(event) {
      const r = plot.getBoundingClientRect();
      pick(closest((100 * (event.clientX - r.left)) / r.width));
    }
    plot.onpointermove = (e) => {
      if (e.pointerType === "mouse" || e.buttons) inspect(e);
    };
    plot.onclick = inspect;
    return { points: $$("i", row), reading: $("bdi", row), precision, values };
  },
);
$("#data-table").innerHTML =
  `<table><caption>Scores for each pretraining checkpoint, by images seen</caption><thead><tr><th>Task</th>${images.map((x) => `<th>${x}M</th>`).join("")}</tr></thead><tbody>${metrics.map(([, n, u, a, , p, v]) => `<tr><th>${n}, ${u} (${a === "↑" ? "higher" : "lower"} is better)</th>${v.map((y) => `<td>${y.toFixed(p)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
const ticks = xx.map((v, i) => {
  const tick = document.createElement("button");
  tick.style.left = v + "%";
  tick.textContent = images[i];
  tick.setAttribute("aria-label", `${images[i]} million images`);
  tick.onclick = () => pick(i);
  $(".ticks").append(tick);
  return tick;
});
let selected = -1;
function pick(i) {
  if (i === selected) return;
  selected = i;
  slider.value = xx[i];
  slider.setAttribute(
    "aria-valuetext",
    images[i] + " million pretraining images",
  );
  $(".study").style.setProperty("--position", xx[i] + "%");
  $("output").textContent = images[i] + "M";
  ticks.forEach((b, j) => b.setAttribute("aria-pressed", j === i));
  rows.forEach(({ points, reading, precision, values }) => {
    points.forEach((point, j) => point.classList.toggle("now", j === i));
    reading.textContent = values[i].toFixed(precision);
  });
}
slider.max = 100;
slider.step = "any";
slider.oninput = () => {
  const i = closest(+slider.value);
  pick(i);
  slider.value = xx[i];
};
slider.onkeydown = (e) => {
  const dest = {
    ArrowRight: selected + 1,
    ArrowUp: selected + 1,
    ArrowDown: selected - 1,
    ArrowLeft: selected - 1,
    Home: 0,
    End: 4,
    PageUp: 4,
    PageDown: 0,
  }[e.key];
  if (dest !== undefined) {
    e.preventDefault();
    pick(Math.min(4, Math.max(0, dest)));
  }
};
pick(images.length - 1);
