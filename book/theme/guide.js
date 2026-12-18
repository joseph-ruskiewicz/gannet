(() => {
  const $ = (selector) => document.querySelector(selector);
  const key = document.documentElement.dataset.chapter;
  const recipes = guideExamples.recipes;
  if (!recipes.length || document.documentElement.hasAttribute("data-resuming"))
    return;
  const langs = ["Rust", "Rust + Polars", "Python", "Python + Polars"];
  let preferred;
  try {
    preferred = localStorage.getItem("gannet-topcoat-language");
  } catch {}
  let lang = Math.max(0, langs.indexOf(preferred));
  const groups = document.querySelectorAll(".tb-tabs");
  for (const group of groups) {
    group.querySelectorAll('[role="tab"]').forEach((button, i) => {
      button.setAttribute("aria-selected", String(i === lang));
    });
  }
  const method = $("#method"),
    tabs = $("#explorer .tb-tabs");
  const firstPrograms = [...tabs.querySelectorAll("code")].map((code) =>
    code.cloneNode(true),
  );
  const metadata = {
    air_passengers: [
      "Air passengers",
      "Monthly passengers in thousands, 1949–1960",
      1949,
      12,
    ],
    co2: ["Mauna Loa CO₂", "Monthly concentration in ppm, 1959–1997", 1959, 12],
    co2_12: [
      "Mauna Loa CO₂",
      "Monthly concentration in ppm, 1959–1970 · first 12 years",
      1959,
      12,
    ],
    ausbeer: [
      "Australian beer",
      "Quarterly production in megalitres, 1956 Q1–2010 Q2",
      1956,
      4,
    ],
    bike_sharing: ["Bike rentals", "Daily rentals, 2011–2012", 2011, 365],
    old_faithful: ["Old Faithful", "Eruption duration (minutes) · elapsed minutes"],
    co2_observed: ["CO₂ with gaps", "CO₂ (ppm) · months since January 1959"],
    online_retail: ["Online retail", "Units purchased · minutes since 1 Dec 2010, 08:26"],
    bike_sharing_hourly: ["Hourly bike rentals", "Rental count · hours since 1 Jan 2011, midnight"],
    irregular_sampling: ["Irregular sine wave", "Amplitude · elapsed time units"],
    orders: ["Simulated orders", "Daily demand over 90 days · seed 7"],
    sunspots: ["Sunspots", "Annual sunspot number, 1700–2008", 1700, 1],
    nile: ["Nile", "Annual river flow in 10⁸ m³, 1871–1970", 1871, 1],
    lynx: ["Canadian lynx", "Annual trappings, 1821–1934", 1821, 1],
    demand: ["Intermittent demand", "Units sold per period"],
    sample: ["Sample series", "Twelve observations"],
    cbf: ["Cylinder, bell and funnel", "Synthetic series of 128 observations"],
  };
  const fmt = (v) =>
    v == null
      ? "—"
      : v !== 0 && (Math.abs(v) < 0.001 || Math.abs(v) >= 1e6)
        ? v.toExponential(2)
        : Number(v.toPrecision(5)).toLocaleString("en-US", {
            maximumFractionDigits: 6,
          });
  const date = (data, i, short = false) => {
    const [, , start, freq] = metadata[data];
    if (!start) return String(i + 1);
    if (data === "bike_sharing") {
      const day = new Date(start, 0, i + 1);
      return day.toLocaleDateString(
        "en-US",
        short
          ? { month: "short", year: "2-digit" }
          : { month: "short", day: "numeric", year: "numeric" },
      );
    }
    if (freq === 4 && !short)
      return Math.floor(start + i / 4) + " Q" + ((i % 4) + 1);
    if (freq === 1 || short) return String(start + Math.floor(i / freq));
    return new Date(start, i).toLocaleDateString("en-US", {
      month: "short",
      year: "numeric",
    });
  };
  const explanations = {
    "First difference":
      "Subtract the previous observation. Negative values indicate a decrease.",
    "Seasonal difference":
      "Subtract the same month a year earlier to remove the repeating annual pattern.",
    Center: "Subtract the mean while keeping the original units.",
    Standardize:
      "Subtract the mean and divide by the sample standard deviation.",
    "Min–max scale": "Map the lowest value to 0 and the highest to 1.",
    "Robust scale":
      "Center on the median and scale by the interquartile range.",
    "Box–Cox":
      "With λ = 0, the transform takes the natural logarithm of each positive value.",
    "Yeo–Johnson":
      "With λ = 0, a positive value becomes the natural logarithm of one plus that value.",
  };
  const axes = {
    forecast: "Forecast",
    year: "Year",
    month: "Month",
    step: "Alignment step",
    bin: "Bin",
    fold: "Fold",
    feature: "Feature",
    lag: "Lag",

    frequency: "Cycles per observation",
  };
  function chart(graph, label, data, tick, color, times) {
    graph.classList.add("series", color);
    const legend = document.createElement("div");
    legend.className = "legend";
    legend.textContent = label;
    graph.prepend(legend);
    const plot = graph.querySelector('[data-chart="plot"]');
    const tip = plot.querySelector("output");
    const axis = graph.querySelector('[data-chart="category-axis"]');
    const n = data.length;
    const center = times
      ? (i) => (times[i] - times[0]) / (times[n - 1] - times[0])
      : (i) => (i + 0.5) / n;
    function nearest(x) {
      let lo = 0, hi = n - 1;
      while (lo < hi) {
        const mid = Math.floor((lo + hi) / 2);
        if (x > (center(mid) + center(mid + 1)) / 2) lo = mid + 1;
        else hi = mid;
      }
      return lo;
    }
    plot.setAttribute("aria-label", label);
    plot.setAttribute("aria-roledescription", "interactive chart");
    let cursor = 0;
    function describe(i) {
      return tick(i) + " · " + (data[i] == null ? "Missing" : fmt(data[i]));
    }
    plot.setAttribute("aria-valuetext", describe(0));
    function show(i) {
      cursor = Math.max(0, Math.min(n - 1, i));
      tip.textContent = describe(cursor);
      plot.setAttribute("aria-valuenow", cursor + 1);
      plot.setAttribute("aria-valuetext", tip.textContent);
      plot.style.setProperty("--cursor", 100 * center(cursor) + "%");
      tip.hidden = false;
      const x = plot.clientWidth * center(cursor);
      tip.style.left =
        Math.max(0, Math.min(plot.clientWidth - tip.offsetWidth, x + 7)) + "px";
    }
    plot.onpointermove = plot.onpointerdown = (event) => {
      const rect = plot.getBoundingClientRect();
      show(nearest((event.clientX - rect.left) / rect.width));
    };
    plot.onpointerleave = plot.onblur = () => {
      tip.hidden = true;
    };
    plot.onfocus = () => show(cursor);
    plot.onkeydown = (event) => {
      const next = {
        ArrowRight: cursor + 1,
        ArrowLeft: cursor - 1,
        Home: 0,
        End: n - 1,
      }[event.key];
      if (!Number.isInteger(next)) return;
      event.preventDefault();
      show(next);
    };

    return () => {
      const steps = Math.min(
        n - 1,
        Math.max(1, Math.floor(plot.clientWidth / 65)),
      );
      axis.replaceChildren();
      for (let j = 0; j <= steps; j++) {
        const i = steps ? nearest(j / steps) : 0;
        if (times && j && center(i) - center(nearest((j - 1) / steps)) < 0.5 / steps) continue;
        const span = document.createElement("span");
        span.dataset.chart = "category";
        span.textContent = tick(i, true);
        span.style.left = 100 * center(i) + "%";
        axis.append(span);
      }
      if (!tip.hidden) show(cursor);
    };
  }
  let labelAxes = [];
  function resizeAxes() {
    labelAxes.forEach((update) => update());
  }
  let active;
  function requirements() {
    $("#requirements").textContent =
      [
        "Enable the datasets feature with Gannet’s default features.",
        "Use polars 0.54 with Gannet’s datasets and polars-lazy features.",
        active.usesPolars
          ? "This Python example needs gannet-ts and polars."
          : "Install gannet-ts and NumPy.",
        "Install gannet-ts and polars.",
      ][lang] +
      (active.times ? " These APIs require Gannet 0.1.2 or later." : "") +
      (key === "arrow" && lang !== 3
        ? lang < 2
          ? " Also enable arrow and add arrow 59."
          : " Also install pyarrow."
        : "");
  }
  function render(alternate, index) {
    const r = active;
    const input = [...(alternate?.values ?? guideExamples.series[r.data])];
    if (r.gap) input.fill(null, ...r.gap);
    const [, units, startYear] = metadata[r.data];
    $("#units").textContent = units;
    $("#attribution").hidden = !["bike_sharing", "bike_sharing_hourly"].includes(r.data);
    $("#retail-credit").hidden = r.data !== "online_retail";
    const plots = $("#plots");
    const source = alternate?.fragment ?? document;
    const options = alternate
      ? source.querySelector("select").options
      : method.options;
    const refs = options[index].dataset.graphs.split(" ");
    plots.replaceChildren(
      ...refs.map((id) =>
        source.querySelector("#graph-" + id).content.cloneNode(true),
      ),
    );
    const inputTick = (i, short) => r.times
      ? String(Number(r.times[i].toFixed(short ? 1 : 4)))
      : date(r.data, i, short);
    const outputTick = (i, short) => {
      if (r.times) return inputTick(i, short);
      switch (r.axis) {
        case "forecast":
          return date(r.data, input.length + i);
        case "lag":
          return String(i);
        case "step":
        case "bin":
          return String(i);
        case "month":
          return new Date(2000, i).toLocaleDateString("en-US", {
            month: "short",
          });
        case "compare":
          return date(r.data, i + 12);
        case "holdout":
          return date(r.data, i + 132);
        case "frequency":
          return (i / (2 * (r.out.length - 1))).toFixed(3);
        case "year":
          return String(startYear + i);
        case "feature":
          return short ? String(i + 1) : r.names[i];
        case "fold":
          return String(i + 1);
        default:
          return date(r.data, i + input.length - r.out.length, short);
      }
    };
    const compare = r.axis === "compare",
      holdout = r.axis === "holdout";
    const original = compare
      ? input.slice(0, 12)
      : holdout
        ? input.slice(132)
        : input;
    const originalTick = compare
      ? (i) => date(r.data, i)
      : holdout
        ? (i) => date(r.data, i + 132)
        : inputTick;
    const originalTitle = compare
      ? String(startYear)
      : holdout
        ? "Actual · " + (startYear + 11)
        : "Original";
    labelAxes = [
      chart(
        plots.firstElementChild,
        originalTitle,
        original,
        originalTick,
        "original",
        r.times,
      ),
    ];
    if (r.out) {
      const label = compare
        ? String(startYear + 1)
        : holdout
          ? "Seasonal naive forecast · " + (startYear + 11)
          : r.axis === "forecast"
            ? "Forecast · next 12 periods"
            : r.label + (r.axis ? " · " + axes[r.axis] : "");
      labelAxes.push(
        chart(plots.lastElementChild, r.times ? "LOESS · elapsed time" : label, r.out, outputTick, "result", r.times),
      );
    }
    $("#score").textContent =
      r.score == null ? "" : r.label + " = " + fmt(r.score);
    $("#annotation").textContent = r.note || explanations[r.label] || "";
    const table = (label, row, tick) =>
      `<div class="table-wrapper"><table><caption>${label}</caption><thead><tr><th>${r.times ? "Elapsed time" : "Index"}</th><th>Value</th></tr></thead><tbody>${row.map((v, i) => `<tr><td data-value="${r.times?.[i] ?? i}">${tick(i)}</td><td data-value="${v}">${fmt(v)}</td></tr>`).join("")}</tbody></table></div>`;
    const details = $("#explorer details");
    function populate() {
      if (!details.open) return;
      const container = $("#data-table");
      container.innerHTML =
        table(originalTitle, original, originalTick) +
        (r.out
          ? table(
              holdout ? "Forecast" : compare ? String(startYear + 1) : r.label,
              r.out,
              outputTick,
            )
          : "");
      container.dispatchEvent(new Event("gridready", { bubbles: true }));
    }
    details.ontoggle = populate;
    populate();
    const programs =
      !alternate && index === 0
        ? firstPrograms
        : source
            .querySelector("#programs-" + index)
            .content.querySelectorAll("code");
    tabs.querySelectorAll("code").forEach((code, i) => {
      code.replaceWith(programs[i].cloneNode(true));
    });
    requirements();
    resizeAxes();
  }
  // Classic scripts keep lazy loading available in file:// previews.
  const cache = new Map();
  function loadDataset(name) {
    if (!cache.has(name)) {
      const script = document.createElement("script");
      script.src = "data/" + key + "-" + name + ".js";
      const request = new Promise((resolve, reject) => {
        script.onload = () => {
          script.remove();
          if (!script.payload) return reject(new Error("Missing chart data"));
          const template = document.createElement("template");
          template.innerHTML = script.payload.markup;
          resolve({ ...script.payload, fragment: template.content });
        };
        script.onerror = () => {
          script.remove();
          reject(new Error("Dataset unavailable"));
        };
        document.head.append(script);
      });
      cache.set(name, request);
      request.catch(() => cache.delete(name));
    }
    return cache.get(name);
  }
  const dataset = $("#dataset");
  const status = $("#dataset-status");
  const catalog = key === "datasets";
  if (catalog) method.parentElement.hidden = true;
  // Only a deliberate dataset change replaces the reader's preference.
  const preferenceKey = "gannet-topcoat-dataset";
  const exampleKey = "gannet-topcoat-example:" + key;
  let preferredDataset, savedExample;
  try {
    preferredDataset = localStorage.getItem(preferenceKey);
    if (!catalog) savedExample = localStorage.getItem(exampleKey);
  } catch {}
  let latest = 0;
  async function choose(name, updateURL = true) {
    const request = ++latest;
    let base = recipes[method.selectedIndex];
    const choices = catalog
      ? recipes.map((r) => r.data)
      : [base.data, ...base.choices];
    if (!choices.includes(name)) {
      const co2 = name === "co2" ? "co2_12" : name === "co2_12" ? "co2" : "";
      name = choices.includes(co2) ? co2 : base.data;
    }
    if (catalog) {
      method.selectedIndex = choices.indexOf(name);
      base = recipes[method.selectedIndex];
    }
    dataset.replaceChildren(
      ...choices.map((id) => new Option(metadata[id][0], id)),
    );
    dataset.value = name;
    status.textContent = "";
    let alternate;
    if (name !== base.data) {
      if (!updateURL) render(null, method.selectedIndex);
      status.textContent = "Loading " + metadata[name][0] + "…";
      try {
        alternate = await loadDataset(name);
        if (request !== latest) return;
        status.textContent = "";
      } catch {
        if (request !== latest) return;
        dataset.value = base.data;
        status.textContent =
          "Couldn’t load that dataset. Showing " + metadata[base.data][0] + ".";
        updateURL = true;
      }
    }
    const index = alternate
      ? alternate.recipes.findIndex((r) => r.label === base.label)
      : method.selectedIndex;
    active = alternate ? alternate.recipes[index] : base;
    render(alternate, index);
    if (updateURL || alternate || index !== 0) {
      const url = new URL(location.href);
      url.searchParams.set("example", base.label);
      if (!catalog && (alternate || active.data === preferredDataset))
        url.searchParams.set("dataset", active.data);
      else url.searchParams.delete("dataset");
      history.replaceState(history.state, "", url);
    }
  }
  const params = new URLSearchParams(location.search);
  const match = recipes.findIndex(
    (recipe) => recipe.label === params.get("example"),
  );
  const selected =
    match >= 0 ? match : recipes.findIndex((r) => r.label === savedExample);
  method.selectedIndex = Math.max(0, selected);
  active = recipes[method.selectedIndex];
  // A shared link overrides the preference for this page only. The dataset
  // catalog also encodes its selection in the example name.
  const requested =
    params.get("dataset") || (catalog && match >= 0 ? active.data : null);
  if (
    requested &&
    (catalog
      ? recipes.some((r) => r.data === requested)
      : [active.data, ...active.choices].includes(requested))
  )
    preferredDataset = requested;
  method.onchange = () => {
    try {
      localStorage.setItem(exampleKey, recipes[method.selectedIndex].label);
    } catch {}
    return choose(preferredDataset);
  };
  dataset.onchange = () => {
    preferredDataset = dataset.value;
    try {
      localStorage.setItem(preferenceKey, preferredDataset);
    } catch {}
    choose(preferredDataset);
  };
  choose(preferredDataset, false);
  // Topcoat's compact search_select uses the native options as its source.
  function searchableMethod() {
    if (
      catalog || recipes.length < 10 ||
      !HTMLElement.prototype.showPopover ||
      !crypto.randomUUID
    )
      return;
    const root = document.createElement("div");
    root.className = "method-search";
    root.innerHTML =
      '<input role="combobox" aria-label="Choose example" aria-autocomplete="list" aria-expanded="false" autocomplete="off" placeholder="Find an example"><div class="options" role="listbox" aria-label="Examples" popover="manual"></div>';
    const input = root.querySelector("input");
    const list = root.querySelector(".options");
    input.value = recipes[method.selectedIndex].label;
    for (const option of method.options) list.append(option.cloneNode(true));
    const field = document.createElement("div");
    field.className = "example-field";
    field.innerHTML = "<span>Example</span>";
    field.append(root);
    method.parentElement.after(field);
    mountSearchSelect(root, true);
    method.parentElement.hidden = true;
    root.addEventListener("selectionchange", (event) => {
      if (event.target !== root || !Array.isArray(event.detail)) return;
      const index = recipes.findIndex(
        (recipe) => recipe.label === event.detail[0],
      );
      if (index < 0) return;
      method.selectedIndex = index;
      method.dispatchEvent(new Event("change"));
    });
    function position() {
      if (!list.matches(":popover-open")) return;
      const box = input.getBoundingClientRect();
      const below = innerHeight - box.bottom;
      const up = below < 200 && box.top > below;
      list.style.width = box.width + "px";
      list.style.left = box.left + "px";
      list.style.maxHeight =
        Math.max(60, Math.min(280, (up ? box.top : below) - 12)) + "px";
      list.style.top =
        (up ? box.top - list.offsetHeight - 4 : box.bottom + 4) + "px";
    }
    list.addEventListener("toggle", position);
    root.addEventListener("selectsearch", position);
    window.addEventListener("resize", position);
    window.addEventListener("scroll", position, { passive: true });
  }
  searchableMethod();
  function setLanguage(i, origin) {
    if (i === lang) return;
    const anchor = origin?.querySelector('[role="tablist"]');
    const before = anchor?.getBoundingClientRect().top;
    lang = i;
    requirements();
    try {
      localStorage.setItem("gannet-topcoat-language", langs[i]);
    } catch {}
    for (const group of groups) {
      if (group === origin) continue;
      const button = group.querySelectorAll('[role="tab"]')[i];
      if (button.getAttribute("aria-selected") !== "true") button.click();
    }
    // Earlier snippets can grow or shrink. Keep the activated row in view.
    if (anchor)
      window.scrollBy({
        top: anchor.getBoundingClientRect().top - before,
        behavior: "instant",
      });
  }
  for (const group of groups) {
    group.addEventListener("tabchange", (e) => setLanguage(e.detail, group));
  }
  function restoreLanguage() {
    try {
      const i = langs.indexOf(localStorage.getItem("gannet-topcoat-language"));
      if (i >= 0) setLanguage(i);
    } catch {}
  }
  window.addEventListener("pageshow", restoreLanguage);
  window.addEventListener("storage", (e) => {
    if (e.key === "gannet-topcoat-language") restoreLanguage();
  });
  new ResizeObserver(resizeAxes).observe($("#plots"));
})();
