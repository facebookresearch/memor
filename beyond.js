(() => {
  const image = document.querySelector("#garden"),
    wipe = document.querySelector("#reveal"),
    view = document.querySelector(".matched"),
    settings = [...document.querySelectorAll("[data-image]")];
  function slide() {
    view.style.setProperty("--split", wipe.value + "%");
    wipe.setAttribute(
      "aria-valuetext",
      wipe.value + "% rendering, " + (100 - wipe.value) + "% photograph",
    );
  }
  wipe.oninput = slide;
  slide();
  for (const button of settings)
    button.onclick = () => {
      const key = button.dataset.image,
        ref = key === "truth";
      settings.forEach((b) => b.setAttribute("aria-pressed", b === button));
      view.classList.toggle("reference", ref);
      image.src = `images/garden-${key}.webp`;
      image.alt = ref
        ? "Held-out photograph"
        : `Garden rendered from ${key} photos`;
      document.querySelector("#n-input").textContent = ref
        ? "Held-out photograph"
        : key + " inputs · drag to compare with the photograph";
      if (+wipe.value === 0) {
        wipe.value = 68;
        slide();
      }
    };
})();
