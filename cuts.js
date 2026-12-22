// Chapters share the poster’s native player, including its one-at-a-time
// playback, error fallback and deferred source resolution. A URL fragment
// identifies a cue for search; only a user action starts the film.
(() => {
  // Only the chapters for the selected film are shown and announced.
  for (const variant of document.querySelectorAll("[data-clip]")) {
    const story = variant.closest(".story");
    variant.addEventListener("click", () => {
      for (const list of story.querySelectorAll(".film-cuts[data-for]"))
        list.hidden = list.dataset.for !== variant.dataset.clip;
    });
  }
  function showVariant(index) {
    if (index.hidden)
      index
        .closest(".story")
        ?.querySelector(`[data-clip="${index.dataset.for}"]`)
        ?.click();
  }
  function revealCue() {
    const target = document.getElementById(location.hash.slice(1));
    if (!target?.hasAttribute("data-cut")) return;
    const list = target.closest(".film-cuts");
    if (list.hidden) {
      showVariant(list);
      target.scrollIntoView({ block: "center", behavior: "instant" });
    }
  }
  addEventListener("hashchange", revealCue);
  revealCue();
  for (const index of document.querySelectorAll(".film-cuts")) {
    const cues = [...index.querySelectorAll("[data-cut]")];
    const frame = document.getElementById(
      cues[0].getAttribute("aria-controls"),
    );
    const video = frame.querySelector("video");
    const story = index.closest("article,#quest");
    const poster =
      frame.querySelector("[data-movie]") || story.querySelector("[data-film]");
    let active;
    // Inspect three exact frames of the new DPT film, rather than replaying
    // predictions from the retired supplementary street viewer.
    const choices = [...story.querySelectorAll("[data-still]")];
    let inspect = null;
    function setInspection(button) {
      inspect = button;
      choices.forEach((item) =>
        item.setAttribute("aria-pressed", String(item === button)),
      );
    }
    if (choices.length) {
      setInspection(null);
      video.addEventListener("playing", () => {
        if (!inspect) return;
        const target = +inspect.dataset.still;
        if (Math.abs(video.currentTime - target) > 0.075)
          video.currentTime = target;
        video.pause();
        inspect = null;
      });
      video.addEventListener("play", () => {
        if (!inspect) setInspection(null);
      });
      video.addEventListener("seeking", () => {
        if (
          !inspect &&
          !choices.some(
            (c) => Math.abs(+c.dataset.still - video.currentTime) < 0.075,
          )
        )
          setInspection(null);
      });
      for (const button of choices)
        button.onclick = () => {
          setInspection(button);
          video.dataset.resume = button.dataset.still;
          if (video.hidden) poster.click();
          else if (video.readyState) {
            video.pause();
            video.currentTime = +button.dataset.still;
            inspect = null;
          }
          frame.scrollIntoView({ block: "nearest", behavior: "instant" });
          button.focus({ preventScroll: true });
        };
    }

    function mark(cue) {
      if (active === cue) return;
      active?.removeAttribute("aria-current");
      cue?.setAttribute("aria-current", "time");
      active = cue;
    }

    function sync() {
      if (frame.hidden || video.hidden || video.ended || video.error)
        return mark(null);
      if (!video.readyState) return;
      const time = video.currentTime;
      mark(cues.findLast((cue) => Number(cue.dataset.cut) <= time));
    }
    for (const event of [
      "timeupdate",
      "seeked",
      "playing",
      "ended",
      "emptied",
      "error",
    ]) {
      video.addEventListener(event, sync);
    }

    for (const cue of cues) {
      cue.addEventListener("click", () => {
        // playFilm reads this on loadedmetadata, including after a host swaps
        // in a Blob URL. Repeated taps during loading only update that target.
        showVariant(index);
        setInspection(null);
        video.dataset.resume = cue.dataset.cut;
        mark(cue);
        if (video.hidden || frame.hidden) {
          poster.click();
        } else if (video.readyState) {
          video.currentTime = Number(cue.dataset.cut);
          if (video.paused) video.play().catch(sync); // Native play remains available.
        }
        // Keep keyboard focus on the cue when both are visible. On a short
        // screen bring the native controls back with the picture.
        const rect = frame.getBoundingClientRect();
        const bar =
          parseFloat(
            getComputedStyle(document.documentElement).scrollPaddingTop,
          ) || 0;
        if (rect.top < bar || rect.bottom > innerHeight) {
          video.focus({ preventScroll: true });
          frame.scrollIntoView({ block: "nearest", behavior: "instant" });
        } else if (document.activeElement === video) {
          cue.focus({ preventScroll: true });
        }
      });
    }
  }
})();
