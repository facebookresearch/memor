// All poster tiles use one pointer response. No motion is required to discover play.
(() => {
  const hover = matchMedia("(hover: hover) and (pointer: fine)");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  for (const tile of document.querySelectorAll(".frame, .programme .reel, .sample-link")) {
    const art = tile.querySelector(".art") || tile;
    tile.addEventListener(
      "pointermove",
      (e) => {
        if (!hover.matches || motion.matches || e.pointerType !== "mouse")
          return;
        const r = art.getBoundingClientRect();
        const offset = (p) =>
          `${(Math.max(-1, Math.min(1, 1 - 2 * p)) * 1.7).toFixed(2)}%`;
        art.style.setProperty("--dx", offset((e.clientX - r.left) / r.width));
        art.style.setProperty("--dy", offset((e.clientY - r.top) / r.height));
      },
      { passive: true },
    );
    tile.addEventListener("pointerleave", () => {
      art.style.removeProperty("--dx");
      art.style.removeProperty("--dy");
    });
  }

  // The film's scaling sequence is the controlled 1B study. Context lives
  // outside the supplied movie, so it never obscures a frame or a caption.
  const movie = document.getElementById("overview-film");
  const context = document.querySelector("#teaser-result");
  const text = context.querySelector("span");
  const timings = [
    [14, 27, "geometry"],
    [27, 35.5, "tracking"],
    [35.5, 53, "grounding"],
    [53, 64, "navigation"],
    [64, 69, "views"],
  ];
  const labels = {
    geometry: "Pose AUC",
    tracking: "WorldTrack APD",
    grounding: "ScanRefer",
    navigation: "TartanDrive 2.0 · open-loop",
    views: "Cam×Time PSNR",
  };
  function syncResult() {
    const time = movie.currentTime;
    const key = timings.find(([from, to]) => time >= from && time < to)?.[2];
    const row = key && document.querySelector(`[data-result="${key}"]`);
    const next = row
      ? `6B · ${labels[key]}: ${row.querySelector(".memor-score").textContent} (${row.querySelector(".difference").textContent})`
      : time >= 72 && time < 85
        ? "Film: 1B study · See 6B results"
        : "Compare 6B results";
    if (next !== text.textContent) text.textContent = next;
  }
  for (const name of ["timeupdate", "seeked", "ended"])
    movie.addEventListener(name, syncResult);
  context.addEventListener("click", () => movie.pause());

  // A smaller stream can always be upgraded without leaving the page, losing
  // position, or starting a paused video. The direct MP4 remains the fallback.
  const choices = document.querySelectorAll(
    ".hd-task,#overview-hd,.original-film,[data-original]",
  );
  for (const link of choices) {
    const host = link.closest(
      ".still-frame,.inline-overview,.screen,.in-place",
    );
    const video = host.querySelector("video");
    if (video.closest("#walk-film")) continue;
    const original = link.innerHTML;
    video.addEventListener("error", () => {
      link.hidden = false;
      link.textContent = "Open original video";
    });
    video.addEventListener("loadedmetadata", () => {
      if (video.dataset.rendition === "small") {
        link.hidden = false;
        link.textContent = "Switch to HD";
      } else {
        link.hidden = true;
        link.innerHTML = original;
      }
    });
    link.addEventListener("click", (event) => {
      if (
        event.ctrlKey ||
        event.metaKey ||
        event.shiftKey ||
        event.altKey ||
        video.error ||
        video.dataset.rendition !== "small" ||
        !video.readyState
      )
        return;
      const id =
        video.dataset.film ||
        host.querySelector("[data-movie]")?.dataset.movie ||
        (video === movie ? "overview" : "quest");
      event.preventDefault();
      const playing = !video.paused,
        rate = video.playbackRate,
        at = video.ended ? 0 : video.currentTime;
      const modes = Array.from(video.textTracks, (track) => track.mode);
      video.dataset.resume = String(at);
      link.hidden = true;
      video.addEventListener(
        "loadedmetadata",
        () => {
          video.playbackRate = rate;
          modes.forEach((mode, i) => {
            if (video.textTracks[i]) video.textTracks[i].mode = mode;
          });
        },
        { once: true },
      );
      playFilm(video, id, false, playing);
      video.focus({ preventScroll: true });
    });
  }
})();
