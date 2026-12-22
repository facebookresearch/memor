(() => {
  const bar = document.querySelector(".bar");
  bar.addEventListener("click", (e) => {
    if (
      e.target.closest("a") &&
      innerWidth < 1360 &&
      document.documentElement.classList.contains("guide-open")
    )
      document.querySelector(".contents-toggle").click();
  });
  const matrix = document.getElementById("table-one");
  // Keep native <details> behavior for deep links, unsupported browsers and
  // reduced motion. Animate the measured height, including rapid reversals.
  const summary = matrix.querySelector("summary");
  let motion = null,
    opening = false;
  summary.addEventListener("click", (event) => {
    if (reduced.matches || !matrix.animate) return;
    event.preventDefault();
    const start = matrix.getBoundingClientRect().height;
    opening = motion ? !opening : !matrix.open;
    motion?.cancel();
    matrix.classList.add("is-moving");
    matrix.open = true;
    const end = opening
      ? matrix.getBoundingClientRect().height
      : summary.getBoundingClientRect().height +
        matrix.offsetHeight -
        matrix.clientHeight;
    const anim = matrix.animate(
      [{ height: start + "px" }, { height: end + "px" }],
      { duration: opening ? 340 : 240, easing: "cubic-bezier(.23,.78,.22,1)" },
    );
    motion = anim;
    anim.onfinish = () => {
      if (motion !== anim) return;
      matrix.open = opening;
      matrix.classList.remove("is-moving");
      motion = null;
    };
  });
  const options = [...matrix.querySelectorAll("[data-columns]")];
  const narrow = matchMedia("(max-width:930px)");
  const headers = [...matrix.querySelectorAll("thead tr:nth-child(2) th")];
  const headerText = headers.map((th) => th.textContent);
  const short = [
    "Geometry",
    "4D tracking",
    "Grounding",
    "Embodiment",
    "Novel views",
    "Offline",
    "Online",
    "Frozen",
  ];
  let tab = "tasks";
  function choose() {
    if (narrow.matches) matrix.dataset.columns = tab;
    else delete matrix.dataset.columns;
    options.forEach((button) =>
      button.setAttribute("aria-pressed", button.dataset.columns === tab),
    );
    headers.forEach((el, i) => {
      const word = document.createElement("span");
      word.textContent = narrow.matches ? short[i] : headerText[i];
      el.setAttribute("aria-label", headerText[i]);
      el.replaceChildren(word);
    });
    for (const cell of matrix.querySelectorAll(".category th"))
      cell.colSpan = narrow.matches ? (tab === "tasks" ? 6 : 4) : 9;
  }
  options.forEach(
    (button) =>
      (button.onclick = () => {
        tab = button.dataset.columns;
        choose();
      }),
  );
  narrow.addEventListener("change", choose);
  choose();
})();
