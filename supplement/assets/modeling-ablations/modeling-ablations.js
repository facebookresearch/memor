(() => {
  "use strict";

  const section = document.getElementById("modeling-ablations");
  if (!section) return;
  const disclosures = Array.from(section.querySelectorAll("details"));
  const toggle = section.querySelector("[data-ma-toggle-all], .ma-toggle-all");

  if (toggle && disclosures.length) {
    const updateToggle = () => {
      toggle.textContent = disclosures.every((detail) => detail.open)
        ? "Collapse all details" : "Expand all details";
    };
    toggle.hidden = false;
    toggle.addEventListener("click", () => {
      const open = disclosures.some((detail) => !detail.open);
      disclosures.forEach((detail) => { detail.open = open; });
      updateToggle();
    });
    disclosures.forEach((detail) => detail.addEventListener("toggle", updateToggle));
    updateToggle();
  }

  function revealHash() {
    let target;
    try {
      target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    } catch {
      return;
    }
    if (!target || !section.contains(target)) return;
    let wasClosed = false;
    for (let detail = target.closest("details"); detail && section.contains(detail);
      detail = detail.parentElement.closest("details")) {
      if (!detail.open) {
        detail.open = true;
        wasClosed = true;
      }
    }
    if (wasClosed) requestAnimationFrame(() => target.scrollIntoView());
  }

  revealHash();
  window.addEventListener("hashchange", revealHash);
  document.addEventListener("click", (event) => {
    const link = event.target.closest?.("a[href^='#']");
    if (link && link.hash === location.hash) revealHash();
  });

  let printState;
  window.addEventListener("beforeprint", () => {
    if (printState) return;
    printState = disclosures.map((detail) => detail.open);
    disclosures.forEach((detail) => { detail.open = true; });
  });
  window.addEventListener("afterprint", () => {
    if (!printState) return;
    disclosures.forEach((detail, index) => { detail.open = printState[index]; });
    printState = undefined;
  });

  const data = window.MEMOR_ABLATIONS;
  if (data) section.querySelectorAll(".ma-explorer[data-group]").forEach(enhanceExplorer);
  section.querySelectorAll("table[data-sortable]").forEach((table) => {
    if (!table.querySelector(".ma-sort-button")) enableSorting(table);
  });
  section.querySelectorAll("table").forEach(shadeMetricColumns);
  section.classList.add("ma-enhanced");

  function element(name, value, attributes = {}) {
    const node = document.createElement(name);
    if (value !== undefined) node.textContent = value;
    for (const [key, setting] of Object.entries(attributes)) node.setAttribute(key, setting);
    return node;
  }

  function svgElement(name, attributes = {}, value) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, setting] of Object.entries(attributes)) node.setAttribute(key, setting);
    if (value !== undefined) node.textContent = value;
    return node;
  }

  function shadeMetricColumns(table) {
    const headings = table.tHead?.querySelectorAll("th[data-rank-direction]");
    if (!headings?.length) return;
    const rows = Array.from(table.tBodies).flatMap((body) => Array.from(body.rows));

    for (const heading of headings) {
      const lower = heading.dataset.rankDirection === "lower";
      const scores = [];
      for (const row of rows) {
        const cell = heading.dataset.metricKey
          ? row.querySelector(`[data-metric-key="${heading.dataset.metricKey}"]`)
          : row.cells[Array.from(heading.parentElement.children).slice(0, heading.cellIndex).reduce((n, cell) => n + cell.colSpan, 0)];
        if (!cell) continue;
        cell.classList.remove("ma-rank-best", "ma-rank-0", "ma-rank-1", "ma-rank-3", "ma-rank-4");
        if (row.hidden || row.parentElement.hidden) continue;
        const raw = (cell.dataset.rankValue ?? cell.dataset.sortValue ?? cell.textContent).trim();
        const score = Number(raw.replace(/^−/, "-"));
        if (raw && Number.isFinite(score)) scores.push({ cell, score });
      }
      if (scores.length < 2) continue;
      scores.sort((first, second) => lower ? first.score - second.score : second.score - first.score);

      let rank = 0;
      scores.forEach(({ cell, score }, index) => {
        if (index === 0 || scores[index - 1].score !== score) rank = index;
        if (rank === 0) cell.classList.add("ma-rank-best");
        if (scores.length < 3) return;
        const scaled = 4 * rank / (scores.length - 1);
        const floor = Math.floor(scaled);
        const level = scaled - floor === .5 ? floor + floor % 2 : Math.round(scaled);
        if (level !== 2) cell.classList.add(`ma-rank-${level}`);
      });
    }
  }

  function enableSorting(table, state = {}) {
    if (!state.key && table.querySelector('th[data-sort-key="formulation"]')) {
      state.key = "formulation";
      state.direction = "ascending";
    }
    const body = table.tBodies[0];
    const rows = Array.from(body.rows);
    const collator = new Intl.Collator("en", { sensitivity: "base" });
    const headers = Array.from(table.tHead.querySelectorAll("th[data-sort-key]"), (column) => {
      const label = column.dataset.sortLabel || column.textContent.trim();
      const button = element("button", undefined, { class: "ma-sort-button", type: "button" });
      const text = element("span");
      text.append(...column.childNodes);
      const indicator = element("span", "↕", { class: "ma-sort-indicator", "aria-hidden": "true" });
      button.append(text, indicator);
      column.append(button);
      button.addEventListener("click", () => {
        const key = column.dataset.sortKey;
        state.direction = state.key === key && state.direction === "ascending"
          ? "descending" : "ascending";
        state.key = key;
        applySort();
      });
      return { column, button, indicator, label };
    });
    applySort();

    function applySort() {
      const active = headers.find(({ column }) => column.dataset.sortKey === state.key);
      for (const header of headers) {
        const { column, button, indicator, label } = header;
        const direction = header === active ? state.direction : undefined;
        const next = direction === "ascending" ? "descending" : "ascending";
        if (direction) column.setAttribute("aria-sort", direction);
        else column.removeAttribute("aria-sort");
        indicator.textContent = direction === "ascending" ? "↑" : direction === "descending" ? "↓" : "↕";
        button.setAttribute("aria-label", `Sort by ${label}, ${next}`);
        button.title = `Sort ${next}`;
      }
      if (!active) return;

      const index = active.column.cellIndex;
      const numeric = active.column.dataset.sortType === "number";
      const items = rows.map((row) => {
        const raw = row.cells[index]?.dataset.sortValue;
        const value = raw?.trim() ? (numeric ? Number(raw) : raw) : undefined;
        return { row, value: numeric && !Number.isFinite(value) ? undefined : value };
      });
      items.sort(({ value: first }, { value: second }) => {
        if (first === undefined) return second === undefined ? 0 : 1;
        if (second === undefined) return -1;
        const order = numeric ? first - second : collator.compare(first, second);
        return state.direction === "descending" ? -order : order;
      });
      body.append(...items.map(({ row }) => row));
    }
  }

  function mergeSettingCells(body, columns) {
    const cells = [...body.rows].map(row => [...row.cells]);
    for (const column of columns) {
      for (let start = 0; start < cells.length;) {
        let end = start + 1;
        while (end < cells.length && cells[end][column].textContent === cells[start][column].textContent) end++;
        if (end - start > 1) {
          cells[start][column].rowSpan = end - start;
          cells[start][column].style.verticalAlign = "middle";
          for (let i = start + 1; i < end; i++) cells[i][column].remove();
        }
        start = end;
      }
    }
  }

  function enhanceExplorer(panel) {
    const group = data.groups[panel.dataset.group];
    const dataset = panel.querySelector(".ma-dataset");
    const views = panel.querySelector(".ma-views");
    const metric = panel.querySelector(".ma-metric");
    const tableRegion = panel.querySelector(".ma-explorer-table");
    const plotRegion = panel.querySelector(".ma-explorer-plot");
    const status = panel.querySelector(".ma-explorer-status");
    if (!group || !dataset || !views || !metric || !tableRegion) return;

    const sorted = {};
    const pose = ["pose", "pose-grid"].includes(panel.dataset.group);
    const poseColumns = [
      ["formulation", "Pose", "text"],
      ["sampling", "Sampling", "text"],
      ["factor", "Factor", "number"],
      ["appendedQueryCls", "+CLS", "number"],
      ["queriesAt518", "Queries (518 × 518)", "number"]
    ].filter(([key]) => panel.dataset.group === "pose" || key !== "formulation");
    fillSelect(dataset, Object.entries(data.datasets), "Average");
    fillSelect(views, [["mean", "Mean across views"], ...data.views.map((view) => [view, view])], "mean");
    fillSelect(metric, Object.entries(data.metrics).map(([key, entry]) => [key, entry.label]), group.selected);
    if (status) status.setAttribute("role", "status");

    for (const select of [dataset, views, metric]) select.addEventListener("change", update);
    update();

    function update() {
      const metricInfo = data.metrics[metric.value];
      const datasetLabel = data.datasets[dataset.value];
      const viewIndex = data.views.indexOf(Number(views.value));
      const metricLabel = metricInfo.unit ? `${metricInfo.label} (${metricInfo.unit})` : metricInfo.label;
      const description = viewIndex < 0 ? "Mean across views" : `${views.value} views`;
      const runLabel = (runId) => group.labels?.[runId] ?? data.runs[runId].label;
      const series = (runId, metricId = metric.value) =>
        data.runs[runId]?.values?.[dataset.value]?.[metricId] || [];
      const metricIds = [...new Set([
        "pose_auc_5", "pointmaps_inlier_thres_103", "z_depth_inlier_thres_103", "metric_pointmaps_inlier_thres_103", metric.value
      ])].filter((metricId) => Object.hasOwn(data.metrics, metricId));
      if (Object.hasOwn(data.metrics, sorted.key) && !metricIds.includes(sorted.key)) {
        sorted.key = metric.value;
      }
      const resolution = panel.dataset.group.startsWith("resolution-");
      const decodingComparison = resolution && group.runIds.every(id => data.runs[id].resolutionMetadata);
      const sampling = !pose && group.runIds.every(id => data.runs[id].samplingMetadata);
      const table = element("table", undefined, { class: resolution ? "ma-table ma-resolution-table" : "ma-table" });
      if (pose) table.setAttribute("data-sortable", "");
      table.append(element("caption", `${group.title} · ${datasetLabel} · ${description}`));
      const head = table.createTHead().insertRow();
      if (pose) {
        for (const [key, label, type] of poseColumns) {
          head.append(element("th", label, { scope: "col", "data-sort-key": key, "data-sort-type": type }));
        }
      } else if (resolution) {
        for (const label of (decodingComparison ? ["Encoding res.", "Decoding res.", "Decoder encoder", "Mean framewise Q / frame", "Mean pose Q / frame"] : ["Encoding res.", "Decoding res.", "Setting"])) head.append(element("th", label, { scope: "col" }));
      } else if (sampling) {
        for (const label of ["Decoder", "Patch ratio", "Edge-guided ratio", "Edge-guided method"]) head.append(element("th", label, { scope: "col" }));
      } else {
        head.append(element("th", "Variant", { scope: "col" }));
      }
      for (const metricId of metricIds) {
        const { label, unit, direction } = data.metrics[metricId];
        const heading = `${label}${unit ? ` (${unit})` : ""}`;
        const column = element("th", heading, { scope: "col" });
        column.dataset.metricKey = metricId;
        column.dataset.rankDirection = direction === "↓" ? "lower" : "higher";
        if (pose) {
          column.dataset.sortKey = metricId;
          column.dataset.sortType = "number";
          column.dataset.sortLabel = heading;
        }
        if (direction === "↑" || direction === "↓") {
          column.append(" ", element("span", direction === "↑" ? "Higher is better" : "Lower is better",
            { class: "ma-sr-only" }), element("span", direction, { "aria-hidden": "true" }));
        }
        head.append(column);
      }
      if (panel.dataset.group === "resolution-early") head.append(element("th", "Training images (M)", { scope: "col" }));
      if (resolution) {
        const top = table.tHead.insertRow(0);
        const cells = [...head.children];
        top.append(element("th", "Variant", { scope: "colgroup", colspan: "2" }));
        for (const cell of cells.slice(2)) { cell.rowSpan = 2; top.append(cell); }
      }
      if (sampling) {
        const top = table.tHead.insertRow(0);
        const cells = [...head.children];
        cells[0].rowSpan = 2; top.append(cells[0]);
        top.append(element("th", "Variant", { scope: "colgroup", colspan: "3" }));
        for (const cell of cells.slice(4)) { cell.rowSpan = 2; top.append(cell); }
      }
      const body = table.createTBody();
      let missing = 0;
      for (const runId of group.runIds) {
        const row = body.insertRow();
        if (group.underlinedRunIds?.includes(runId)) row.classList.add("ma-selected-entry");
        if (pose) {
          row.dataset.runId = runId;
          const metadata = data.runs[runId].poseMetadata;
          for (const [index, [key]] of poseColumns.entries()) {
            const raw = metadata?.[key];
            const flag = typeof raw === "boolean";
            const label = flag ? (raw ? "Yes" : "No") : raw;
            const display = key === "sampling" && metadata?.bidirectional
              ? `${label} (bidirectional)` : label;
            const cell = element(index ? "td" : "th", display ?? "—", {
              "data-sort-value": flag ? Number(raw) : raw ?? ""
            });
            if (!index) {
              cell.scope = "row";
              if (group.rowBadges?.[runId]) {
                cell.append(element("span", group.rowBadges[runId], { class: "ma-row-badge" }));
              }
            }
            row.append(cell);
          }
        } else if (resolution) {
          const fields = runLabel(runId).match(/^(\d+) \/ (\d+), (.+)$/);
          (decodingComparison ? data.runs[runId].resolutionMetadata : fields.slice(1)).forEach((v, i) => {
            const cell = element(i ? "td" : "th", v, { class: "ma-setting-cell", ...(i ? {} : { scope: "row" }) });
            if (i === 2 && ["framewise-sobel-075", "resolution-low-lr-7e-5"].includes(runId)) {
              cell.append(element("small", "Best in family", { class: "ma-setting-subtitle" }));
            }
            row.append(cell);
          });
        } else if (sampling) {
          data.runs[runId].samplingMetadata.forEach((v, i) => {
            const cell = element(i ? "td" : "th", undefined, { class: "ma-setting-cell", ...(i ? {} : { scope: "row" }) });
            if (i === 1 && v === "12.5%") {
              const mark = element("mark", undefined, { class: "ma-sparse-highlight" });
              mark.append(element("strong", v)); cell.append(mark);
            } else cell.textContent = v;
            row.append(cell);
          });
        } else {
          row.append(element("th", runLabel(runId), { scope: "row" }));
        }
        for (const metricId of metricIds) {
          const values = series(runId, metricId);
          const value = viewIndex < 0 ? mean(values) : values[viewIndex];
          const available = Number.isFinite(value);
          const cell = element("td", available ? value.toFixed(data.metrics[metricId].decimals) : "—");
          cell.dataset.metricKey = metricId;
          cell.dataset.rankValue = available ? value : "";
          if (pose) cell.dataset.sortValue = available ? value : "";
          row.append(cell);
          if (!available) missing++;
        }
      }
      if (panel.dataset.group === "resolution-early") {
        [...body.rows].forEach((row, i) => row.append(element("td", data.runs[group.runIds[i]].trainingImagesM.toFixed(3))));
      }
      tableRegion.replaceChildren(table);
      if (pose) enableSorting(table, sorted);
      shadeMetricColumns(table);
      mergeSettingCells(body, group.mergedSettingColumns || []);

      if (status) {
        const coverage = missing ? " Dashes indicate unavailable results." : "";
        status.textContent = `${datasetLabel} · ${description} · ${group.runIds.length} variants.${coverage}`;
      }

      if (plotRegion) {
        plotRegion.replaceChildren();
        const plot = createPlot(group.plotIds || [], runLabel, series, metricLabel, datasetLabel);
        if (plot) plotRegion.append(plot);
      }
    }
  }

  function fillSelect(select, options, initial) {
    if (select.options.length) return;
    for (const [value, label] of options) select.add(element("option", label, { value }));
    if (options.some(([value]) => String(value) === initial)) select.value = initial;
  }

  function mean(values) {
    const complete = data.views.every((_, index) => Number.isFinite(values[index]));
    if (!complete) return undefined;
    return data.views.reduce((sum, _, index) => sum + values[index], 0) / data.views.length;
  }

  function createPlot(runIds, runLabel, series, metricLabel, datasetLabel) {
    const styles = [
      { color: "#1d5b84", dash: "" },
      { color: "#a14212", dash: "7 4" },
      { color: "#287051", dash: "2 4" },
      { color: "#674a84", dash: "10 4 2 4" }
    ];
    const lines = runIds.slice(0, styles.length).map((id, index) => ({
      label: runLabel(id), values: series(id), ...styles[index]
    })).filter((line) => line.values.some(Number.isFinite));
    if (!lines.length) return null;

    const allValues = lines.flatMap((line) => line.values).filter(Number.isFinite);
    const min = Math.min(...allValues);
    const max = Math.max(...allValues);
    const padding = (max - min) * .08 || Math.abs(max) * .08 || 1;
    const low = min - padding;
    const high = max + padding;
    const plot = svgElement("svg", { viewBox: "0 0 580 254", role: "img",
      "aria-label": `${metricLabel} by view count, ${datasetLabel}. Select individual view counts in the table for exact values.`
    });
    plot.append(svgElement("title", {}, `${metricLabel} by view count, ${datasetLabel}`));
    const left = 74;
    const right = 560;
    const top = 35;
    const bottom = 194;
    const firstView = data.views[0];
    const viewSpan = data.views[data.views.length - 1] - firstView;
    const x = (index) => left + (data.views[index] - firstView) / viewSpan * (right - left);
    const y = (value) => bottom - (value - low) / (high - low) * (bottom - top);

    plot.append(svgElement("text", { x: left, y: 19, fill: "#172630" }, metricLabel));
    plot.append(svgElement("path", { d: `M ${left} ${top} V ${bottom} H ${right}`,
      fill: "none", stroke: "#738796" }));
    for (let tick = 0; tick <= 4; tick++) {
      const value = low + (high - low) * tick / 4;
      const height = y(value);
      plot.append(svgElement("line", { x1: left, y1: height, x2: right, y2: height, stroke: "#ccd9e1" }));
      plot.append(svgElement("text", { x: left - 8, y: height + 5, "text-anchor": "end",
        fill: "#495d6a" }, Number(value.toPrecision(4))));
    }
    data.views.forEach((view, index) => {
      const position = x(index);
      plot.append(svgElement("line", { x1: position, x2: position, y1: bottom, y2: bottom + 5,
        stroke: "#738796" }));
      plot.append(svgElement("text", { x: position, y: bottom + (index === 1 ? 38 : 20),
        "text-anchor": "middle", fill: "#495d6a" }, view));
    });
    plot.append(svgElement("text", { x: (left + right) / 2, y: 247, "text-anchor": "middle",
      fill: "#495d6a" }, "Number of views"));

    const legend = element("ul", undefined, { class: "ma-plot-legend" });
    for (const { label, values, color, dash } of lines) {
      let path = "";
      data.views.forEach((_, index) => {
        if (!Number.isFinite(values[index])) return;
        path += `${Number.isFinite(values[index - 1]) ? "L" : "M"} ${x(index)} ${y(values[index])} `;
      });
      plot.append(svgElement("path", { d: path, fill: "none", stroke: color,
        "stroke-width": 2, "stroke-dasharray": dash }));
      data.views.forEach((_, index) => {
        if (Number.isFinite(values[index])) {
          plot.append(svgElement("circle", { cx: x(index), cy: y(values[index]), r: 3, fill: color }));
        }
      });

      const key = svgElement("svg", { viewBox: "0 0 32 10", "aria-hidden": "true" });
      key.append(svgElement("line", { x1: 0, y1: 5, x2: 32, y2: 5, stroke: color,
        "stroke-width": 2, "stroke-dasharray": dash }));
      const item = element("li");
      item.append(key, label);
      legend.append(item);
    }
    const fragment = document.createDocumentFragment();
    fragment.append(plot, legend);
    return fragment;
  }
})();
