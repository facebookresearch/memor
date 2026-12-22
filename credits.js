(() => {
  const dialog = document.getElementById("people-dialog");
  const opener = document.getElementById("credits");
  const tabs = [...dialog.querySelectorAll('.credit-switch [role="tab"]')];
  const panels = tabs.map((tab) =>
    document.getElementById(tab.getAttribute("aria-controls")),
  );
  const standalone = !!dialog.dataset.standalone;
  if (opener) {
    opener.setAttribute("aria-haspopup", "dialog");
    opener.setAttribute("aria-controls", dialog.id);
  }

  function jump(panel, role) {
    const heading = panel.querySelector(`[data-credit="${role}"] h3`);
    if (!heading || role === "leads") {
      panel.scrollTop = 0;
      return;
    }
    panel.scrollTop +=
      heading.getBoundingClientRect().top -
      panel.getBoundingClientRect().top -
      20;
  }

  // Keep the same group in view when changing the reading, even on a phone.
  function currentGroup(panel) {
    if (!panel.scrollTop) return null;
    const groups = [...panel.querySelectorAll("[data-credit]")];
    if (panel.scrollHeight - panel.scrollTop - panel.clientHeight < 2) {
      return groups.at(-1).dataset.credit;
    }
    const top = panel.getBoundingClientRect().top + 32;
    return groups
      .reverse()
      .find((group) => group.getBoundingClientRect().top <= top)?.dataset
      .credit;
  }

  const picker = dialog.querySelector("#meme-picker"),
    screen = dialog.querySelector("#meme-screen"),
    play = dialog.querySelector("#meme-play");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  let video,
    playing = !motion.matches && !navigator.connection?.saveData,
    roleHint;
  function unload() {
    if (!video) return;
    releaseFilm(video);
    video.remove();
    video = null;
  }
  function showMeme(explicitPlay = false) {
    unload();
    if (motion.matches && explicitPlay !== true) playing = false;
    const option = picker.selectedOptions[0];
    const current = document.createElement("video");
    if (standalone && !location.href.startsWith("about:")) {
      try {
        history.replaceState(null, "", "#" + option.value);
      } catch {}
    }
    current.loop = true;
    current.muted = true;
    current.playsInline = true;
    current.preload = "none";
    current.setAttribute(
      "aria-label",
      option.textContent + " contribution meme",
    );
    video = current;
    screen.replaceChildren(current);
    dialog.querySelector("#meme-count").textContent =
      `${String(picker.selectedIndex + 1).padStart(2, "0")} / ${picker.length}`;
    play.textContent = "Play";
    current.onplaying = () => {
      if (
        current !== video ||
        !playing ||
        (!standalone && (!dialog.open || panels[1].hidden))
      )
        current.pause();
      else play.textContent = "Pause";
    };
    current.onpause = () => {
      if (current === video) play.textContent = "Play";
    };
    current.onerror = () => {
      if (current === video) play.textContent = "Retry";
    };
    if (playing) playFilm(current, "memes/" + option.value);
    else {
      current.preload = "auto";
      current.src = "films/memes/" + option.value + ".mp4";
    }
  }
  function change(delta) {
    picker.selectedIndex =
      (picker.selectedIndex + delta + picker.length) % picker.length;
    showMeme();
  }
  dialog.querySelector("#meme-prev").onclick = () => change(-1);
  dialog.querySelector("#meme-next").onclick = () => change(1);
  picker.onchange = showMeme;
  play.onclick = () => {
    if (!video) return;
    if (video.error || video.readyState === 0) {
      playing = true;
      showMeme(true);
      return;
    }
    if (video.paused) {
      playing = true;
      video.play().catch(() => {
        play.textContent = "Play";
      });
    } else {
      playing = false;
      video.pause();
    }
  };
  dialog.addEventListener("keydown", (e) => {
    if (
      (!standalone && panels[1].hidden) ||
      e.target === picker ||
      tabs.includes(e.target) ||
      !["ArrowLeft", "ArrowRight"].includes(e.key)
    )
      return;
    e.preventDefault();
    change(e.key === "ArrowRight" ? 1 : -1);
  });
  let swipe;
  screen.addEventListener(
    "touchstart",
    (e) => {
      swipe = e.touches.length === 1 ? e.touches[0] : null;
    },
    { passive: true },
  );
  screen.addEventListener(
    "touchend",
    (e) => {
      if (!swipe) return;
      const dx = e.changedTouches[0].clientX - swipe.clientX,
        dy = e.changedTouches[0].clientY - swipe.clientY;
      swipe = null;
      if (Math.abs(dx) > 45 && Math.abs(dx) > Math.abs(dy) * 1.5)
        change(dx < 0 ? 1 : -1);
    },
    { passive: true },
  );
  dialog.addEventListener("close", unload);
  motion.addEventListener("change", () => {
    if (motion.matches) {
      playing = false;
      if (video) {
        cancelStart(video);
        video.pause();
      }
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) video?.pause();
    else if (playing && (standalone || (dialog.open && !panels[1].hidden)))
      video?.play().catch(() => {});
  });

  if (standalone) {
    const initial = location.hash.slice(1);
    if (Array.from(picker.options).some((option) => option.value === initial))
      picker.value = initial;
    showMeme();
    return;
  }
  function select(index, role) {
    if (index === 0) {
      unload();
      roleHint = role;
    }
    tabs.forEach((tab, i) => {
      tab.setAttribute("aria-selected", String(i === index));
      tab.tabIndex = i === index ? 0 : -1;
      panels[i].hidden = i !== index;
    });
    if (index === 1) {
      const key = roleHint || (panels[0].scrollTop > 0 ? role : "team");
      picker.selectedIndex = Math.max(
        0,
        Array.from(picker.options).findIndex((o) => o.dataset.group === key),
      );
      panels[1].scrollTop = 0;
      showMeme();
    } else jump(panels[0], role);
  }

  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => {
      if (panels[i].hidden)
        select(
          i,
          i ? currentGroup(panels[0]) : picker.selectedOptions[0].dataset.group,
        );
    });
    tab.addEventListener("keydown", (event) => {
      const index = { ArrowLeft: 1 - i, ArrowRight: 1 - i, Home: 0, End: 1 }[
        event.key
      ];
      if (index === undefined) return;
      event.preventDefault();
      tabs[index].focus();
      tabs[index].click();
    });
  });

  // main.js owns the existing Contributions button and native dialog dismissal.
  opener.addEventListener("click", () => select(0, null));
  document.getElementById("memes").addEventListener("click", () => {
    roleHint = null;
    dialog.showModal();
    select(1, "team");
    tabs[1].focus({ preventScroll: true });
  });
  const items = document.querySelectorAll(".byline [data-credit]");
  function highlight(role) {
    items.forEach((item) =>
      item.classList.toggle("credit-match", item.dataset.credit === role),
    );
  }
  for (const item of items) {
    const role = item.dataset.credit;
    item.addEventListener("pointerenter", (event) => {
      if (event.pointerType === "mouse") highlight(role);
    });
    item.addEventListener("pointerleave", () => highlight(null));
    item.addEventListener("focus", () => {
      if (item.matches(":focus-visible")) highlight(role);
    });
    item.addEventListener("blur", () => highlight(null));
    if (item.matches("button")) {
      item.addEventListener("click", () => {
        dialog.showModal();
        select(0, role);
      });
    }
  }
})();
