// A site host may resolve a relative media path to a local Blob after play().
// Keep the click alive across source replacements, but stop observing once the
// first frame plays so a later user pause can never be overridden.
const starting = new WeakMap();
const localStreams = new WeakMap();
function cancelStart(video) {
  starting.get(video)?.abort();
  starting.delete(video);
  video.removeAttribute("aria-busy");
}
function releaseFilm(video) {
  cancelStart(video);
  video.pause();
  video.removeAttribute("src");
  video.load();
  if (localStreams.has(video)) {
    URL.revokeObjectURL(localStreams.get(video));
    localStreams.delete(video);
  }
}
// Choose by physical display width, not just CSS width. For example, a
// high-density phone can resolve the HD source even in portrait mode.
const compactFilms = new Set(
  "overview quest recon online tracking grounding navigation synthesis dynamic splatting beyond locomotion avatar launch ring".split(
    " ",
  ),
);
function hasSmallFilm(id) {
  if (!compactFilms.has(id)) return false;
  const c = navigator.connection;
  return !!(
    c?.saveData ||
    ["slow-2g", "2g"].includes(c?.effectiveType) ||
    innerWidth * (devicePixelRatio || 1) <= 960
  );
}
function playFilm(video, id, compact = hasSmallFilm(id), autoplay = true) {
  cancelStart(video);
  const controller = new AbortController(),
    { signal } = controller;
  starting.set(video, controller);
  const path = compact ? `films/mobile/${id}.mp4` : `films/${id}.mp4`;
  video.setAttribute("aria-busy", "true");
  video.preload = "auto";
  function attempt() {
    if (!autoplay || signal.aborted || !video.paused) return;
    video.play().catch((e) => {
      // AbortError is expected when the hosting page replaces the source.
      // Keep native controls available if the browser requires a second tap.
      if (!signal.aborted && e.name !== "AbortError")
        video.removeAttribute("aria-busy");
    });
  }
  const watch = new MutationObserver(() => {
    if (video.getAttribute("src")?.startsWith("blob:")) attempt();
  });
  watch.observe(video, { attributes: true, attributeFilter: ["src"] });
  signal.addEventListener("abort", () => watch.disconnect(), { once: true });
  video.addEventListener(
    "loadedmetadata",
    () => {
      const t = Number(video.dataset.resume);
      if (t > 0 && t < video.duration) video.currentTime = t;
      if (autoplay) attempt();
      else cancelStart(video);
    },
    { signal },
  );
  video.addEventListener("playing", () => cancelStart(video), { signal });
  video.addEventListener("error", () => cancelStart(video), { signal });
  function bind(src) {
    if (!signal.aborted) {
      video.src = src;
      video.dataset.rendition = compact ? "small" : "full";
      attempt();
    }
  }
  // Generic localhost servers such as Python's http.server ignore Range.
  // In that case a local Blob keeps scrubbing and chapter resume functional.
  if (
    id !== "blink" &&
    ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)
  ) {
    fetch(path, { headers: { Range: "bytes=0-0" }, signal })
      .then(async (response) => {
        if (response.status !== 200) {
          response.body?.cancel();
          bind(path);
          return;
        }
        const bytes = await response.blob();
        if (signal.aborted) return;
        const url = URL.createObjectURL(bytes);
        localStreams.set(video, url);
        bind(url);
      })
      .catch(() => bind(path));
  } else bind(path);
}
