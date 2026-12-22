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
    a10: ["Diabetes drug subsidies", "Monthly Australian subsidies in millions of AUD", 1991, 12, 6],
    elecequip: ["Electrical equipment", "Monthly euro area production index, 2005 = 100", 1996, 12],
    uschange: ["US consumption growth", "Quarterly change in US consumption (%)", 1970, 4],
    tourism: ["Australian tourism", "Quarterly overnight trips in thousands, all regions and purposes", 1998, 4],
    gasoline: ["US gasoline supply", "Weekly supply in millions of barrels per day", 1991, 52],
    elecdemand_14: ["Victorian electricity demand · 14 days", "Half-hourly demand in GW, 1–14 Jan 2014", 2014, 48],
    elecdemand: ["Victorian electricity demand", "Half-hourly electricity demand in GW, 2014", 2014, 48],
    bike_sharing: ["Bike rentals", "Daily rentals, 2011–2012", 2011, 365],
    old_faithful: [
      "Old Faithful",
      "Eruption duration (minutes) · elapsed minutes",
    ],
    co2_observed: ["CO₂ with gaps", "CO₂ (ppm) · months since January 1959"],
    online_retail: [
      "Online retail",
      "Units purchased · minutes since 1 Dec 2010, 08:26",
    ],
    bike_sharing_hourly: [
      "Hourly bike rentals",
      "Rental count · hours since 1 Jan 2011, midnight",
    ],
    irregular_sampling: [
      "Irregular sine wave",
      "Amplitude · elapsed time units",
    ],
    orders: ["Simulated orders", "Daily demand over 90 days · seed 7"],
    sunspots: ["Sunspots", "Annual sunspot number, 1700–2008", 1700, 1],
    nile: ["Nile", "Annual river flow in 10⁸ m³, 1871–1970", 1871, 1],
    lynx: ["Canadian lynx", "Annual trappings, 1821–1934", 1821, 1],
    demand: ["Intermittent demand", "Units sold per period"],
    sample: ["Sample series", "Twelve observations"],
    GunPoint: ["GunPoint · hand movements"],
    ECG200: ["ECG200 · heartbeats"],
    ArrowHead: ["ArrowHead · outline shapes"],
    cbf_13: ["Cylinder–Bell–Funnel · seed 13"],
    cbf_7: ["Cylinder–Bell–Funnel · seed 7"],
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
  const demandMonth = new Intl.DateTimeFormat("en-US", { month: "short", timeZone: "UTC" });
  const demandTime = new Intl.DateTimeFormat("en-US", {
    month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
    hourCycle: "h23", timeZone: "UTC",
  });
  const date = (data, i, short = false) => {
    const [, , start, freq, offset = 0] = metadata[data];
    i += offset;
    if (data === "elecdemand_14" && short)
      return new Date(Date.UTC(start, 0, 1, 0, i * 30)).toISOString().slice(5, 10);
    if (data === "elecdemand" || data === "elecdemand_14")
      return (short ? demandMonth : demandTime).format(Date.UTC(start, 0, 1, 0, i * 30));
    if (data === "gasoline")
      return new Date(Date.UTC(start, 1, 2 + 7 * i)).toISOString().slice(0, short ? 4 : 10);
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
    block: "12-observation block",
    month: "Month",
    step: "Alignment step",
    bin: "Bin",
    fold: "Fold",
    feature: "Feature",
    lag: "Lag",

    frequency: "Cycles per observation",
  };
  function chart(graph, label, data, tick, color, times, reading) {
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
      let lo = 0,
        hi = n - 1;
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
      if (reading) return tick(i) + " · " + reading(i);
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
        if (
          times &&
          j &&
          center(i) - center(nearest((j - 1) / steps)) < 0.5 / steps
        )
          continue;
        const span = document.createElement("span");
        span.dataset.chart = "category";
        span.textContent = tick(i, true);
        span.style.left = 100 * center(i) + "%";
        axis.append(span);
      }
      // Rounding to a sample can put neighboring ticks closer than the
      // nominal step. Measure the rendered dates and reserve both ends.
      const labels = Array.from(axis.children);
      if (labels.length > 1) {
        const bounds = labels.map(label => label.getBoundingClientRect());
        const gap = 12;
        let right = bounds[0].right;
        const last = bounds.at(-1);
        for (let i = 1; i < labels.length - 1; i++) {
          if (bounds[i].left < right + gap || bounds[i].right + gap > last.left)
            labels[i].remove();
          else right = bounds[i].right;
        }
        if (last.left < right + gap) labels.at(-1).remove();
      }
      if (!tip.hidden) show(cursor);
    };
  }
  // All three models use the same test order. Keep the highlighted row
  // when changing classifiers, even when it moves to another panel.
  let inspectedDataset, inspectedRow;
  function compareClassifiers(plots, r, models, names) {
    if (inspectedDataset !== r.data) {
      inspectedDataset = r.data;
      inspectedRow = "";
    }
    const { truth } = r.clusters;
    const summary = $("#classification-summary") ?? document.createElement("div");
    summary.id = "classification-summary";
    summary.className = "table-wrapper";
    summary.setAttribute("aria-live", "polite");
    plots.before(summary);
    const table = document.createElement("table");
    summary.replaceChildren(table);
    const head = table.createTHead().insertRow();
    const body = table.createTBody();
    for (const label of ["Classifier", "Correct", "Accuracy"]) {
      const cell = document.createElement("th");
      cell.textContent = label;
      head.append(cell);
    }
    const signal = document.createElement("th");
    head.append(signal);
    const predictions = models.map((model) => {
      const labels = model.clusters.labels;
      const correct = labels.filter((v, i) => v === truth[i]).length;
      const row = body.insertRow();
      if (model.label === r.label) row.className = "current-model";
      row.insertCell().textContent = model.label;
      row.insertCell().textContent = correct + " / " + truth.length;
      row.insertCell().textContent = (100 * correct / truth.length).toFixed(1) + "%";
      return row.insertCell();
    });
    return (id) => {
      inspectedRow = id;
      signal.hidden = id === "";
      signal.textContent = id === "" ? "" :
        "S" + String(+id + 1).padStart(2, "0") + " · actual " + names[truth[id]];
      predictions.forEach((cell, i) => {
        cell.hidden = signal.hidden;
        cell.textContent = id === "" ? "" : names[models[i].clusters.labels[id]];
      });
    };
  }

  function clusterPlots(plots, r, rows, models) {
    const { labels, truth, centers, indices, kind } = r.clusters;
    const real = { GunPoint: ["Class 1", "Class 2"], ECG200: ["Class −1", "Class 1"],
      ArrowHead: ["Class 0", "Class 1", "Class 2"] }[r.data];
    const shapes = real ?? (truth ? ["Cylinder", "Bell", "Funnel"] : []);
    const compare = r.clusters.predicted && compareClassifiers(plots, r, models, shapes);
    if (compare) compare(inspectedRow);
    const width = r.clusters.window;
    if (width) {
      const source = rows;
      rows = labels.map((_, i) => source.slice(i * width, (i + 1) * width));
    }
    const signals = rows.map((row) => {
      if (!r.standardized) return row;
      const mean = row.reduce((a, b) => a + b) / row.length;
      const sd = Math.sqrt(
        row.reduce((s, v) => s + (v - mean) ** 2, 0) / row.length,
      );
      return row.map((v) => (v - mean) / sd);
    });
    const id = (i) => "S" + String(i + 1).padStart(2, "0");
    const groups = centers.map((_, k) =>
      labels.flatMap((v, i) => (v === k ? [i] : [])),
    );
    const titles = centers.map((_, k) =>
      r.clusters.predicted || r.label === "DTW nearest neighbor"
        ? "Predicted " + shapes[k].toLowerCase()
        : "Cluster " + k,
    );
    const names = centers.map((_, k) =>
      indices ? kind + " " + id(indices[k]) : kind,
    );
    const memberName = (i) =>
      id(i) +
      " · " +
      (truth ? shapes[truth[i]] : date(r.data, i * width) + " – " + date(r.data, (i + 1) * width - 1)) +
      (r.silhouettes ? " · silhouette " + r.silhouettes[i].toFixed(3) : "");
    $("#units").textContent =
      rows.length +
      " signals · " + rows[0].length + " samples each · " +
      (r.standardized ? "standardized amplitude" : "amplitude") +
      " · thick line = " +
      kind.toLowerCase();
    const graphs = [...plots.children];
    const highlights = [];
    const axes = groups.map((members, k) => {
      const graph = graphs[k];
      const paths = [...graph.querySelectorAll("path")];
      const legend = document.createElement("div");
      legend.className = "cluster-heading";
      const title = document.createElement("strong");
      title.textContent = titles[k] + " · " + members.length + " signals";
      const counts = document.createElement("span");
      counts.textContent = shapes
        .map((name, j) => {
          const n = members.filter((i) => truth[i] === j).length;
          if (real) return n ? name + " × " + n : "";
          return n ? n + " " + name.toLowerCase() + (n === 1 ? "" : "s") : "";
        })
        .filter(Boolean)
        .join(" · ");
      const field = document.createElement("label");
      field.className = "tb-native-select";
      const select = document.createElement("select");
      select.dataset.slot = "select";
      select.setAttribute("aria-label", "Highlight a signal in " + titles[k]);
      select.add(new Option("All signals", ""));
      for (const i of members) select.add(new Option(memberName(i), i));
      field.append(select);
      legend.append(title, counts, field);
      const update = chart(
        graph,
        names[k],
        centers[k],
        (i, short) => (short ? String(i + 1) : "Sample " + (i + 1)),
        "cluster",
        null,
        (i) => {
          const selected = select.value;
          const member =
            selected === ""
              ? ""
              : " · " + id(+selected) + " " + fmt(signals[selected][i]);
          return names[k] + " " + fmt(centers[k][i]) + member;
        },
      );
      graph.style.setProperty(
        "--cluster-color",
        ["var(--blue)", "var(--teal)", "var(--purple)"][k % 3],
      );
      graph.before(legend);
      const highlight = () => {
        graph.classList.toggle("inspecting", select.value !== "");
        members.forEach((m, j) =>
          paths[j].classList.toggle("chosen", String(m) === select.value),
        );
        update();
      };
      highlights.push([select, highlight]);
      select.onchange = () => {
        if (compare) {
          compare(select.value);
          for (const [other, refresh] of highlights) {
            if (other !== select && other.value !== "") {
              other.value = "";
              refresh();
            }
          }
        }
        highlight();
      };
      if (compare && inspectedRow !== "" && members.includes(+inspectedRow)) {
        select.value = inspectedRow;
        highlight();
      }
      return update;
    });
    return {
      axes,
      table: () =>
        groups
          .map((members, k) => {
            const head = [names[k], ...members.map(memberName)]
              .map((n) => "<th>" + n + "</th>")
              .join("");
            const body = centers[k]
              .map((v, j) => {
                const cells = [v, ...members.map((m) => signals[m][j])]
                  .map((x) => '<td data-value="' + x + '">' + fmt(x) + "</td>")
                  .join("");
                return "<tr><td>" + (j + 1) + "</td>" + cells + "</tr>";
              })
              .join("");
            return (
              '<div class="table-wrapper"><table><caption>' +
              titles[k] +
              "</caption><thead><tr><th>Sample</th>" +
              head +
              "</tr></thead><tbody>" +
              body +
              "</tbody></table></div>"
            );
          })
          .join(""),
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
  function featureCharts(rows, name) {
    const picker = $("#feature-source");
    picker.value = name;
    $("#feature-guide").removeAttribute("aria-busy");
    $("#feature-context").textContent = status.textContent || metadata[name][1];
    for (const panel of document.querySelectorAll("[data-feature]")) {
      const row = rows[panel.dataset.feature];
      panel.hidden = false;
      panel.className = "chart-box";
      panel.innerHTML = row.markup;
      const graph = panel.querySelector(".graph");
      const tick = (i) => row.ticks?.[i] ?? String(i);
      labelAxes.push(chart(graph, row.label, row.data, tick, "result"));
      if (row.mark != null) {
        const marker = document.createElement("span");
        marker.className = "feature-marker";
        marker.style.left = (100 * (row.mark + 0.5)) / row.data.length + "%";
        graph.querySelector('[data-chart="plot"]').append(marker);
      }
      const values = document.createElement("div");
      values.className = "feature-values";
      for (const [title, value] of [
        ["catch22 v1.0", row.reference],
        ["Gannet 0.1.3", row.gannet],
      ]) {
        const item = document.createElement("span");
        const result = document.createElement("strong");
        result.textContent = fmt(value);
        item.append(title + " ", result);
        values.append(item);
      }
      const note = document.createElement("div");
      note.className = "feature-note";
      note.textContent = row.note;
      const names = document.createElement("code");
      names.textContent = row.name;
      panel.append(values, note, names);
    }
  }

  function render(alternate, index) {
    const r = active;
    const input = [...(r.before ?? alternate?.values ?? guideExamples.series[r.data])];
    if (r.gap) input.fill(null, ...r.gap);
    const [, units, startYear] = metadata[r.data];
    $("#units").textContent = units;
    $("#attribution").hidden = ![
      "bike_sharing",
      "bike_sharing_hourly",
    ].includes(r.data);
    $("#retail-credit").hidden = r.data !== "online_retail";
    const plots = $("#plots");
    const source = alternate?.fragment ?? document;
    if (!r.programs) {
      const options = alternate
        ? source.querySelector("select").options
        : method.options;
      const refs = options[index].dataset.graphs.split(" ");
      plots.replaceChildren(
        ...refs.map((id) =>
          source.querySelector("#graph-" + id).content.cloneNode(true),
        ),
      );
    }
    const inputTick = (i, short) =>
      r.times && !r.calendar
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
          return date(r.data, i + (r.block ?? 12));
        case "holdout":
          return date(r.data, i + input.length - r.out.length);
        case "frequency":
          return r.spacing ? fmt(i * r.spacing) : (i / (2 * (r.out.length - 1))).toFixed(3);
        case "block":
          return String(i + 1);
        case "year":
          return String((r.firstYear ?? startYear) + i);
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
      ? input.slice(0, r.block ?? 12)
      : holdout
        ? input.slice(-r.out.length)
        : input;
    const originalTick = compare
      ? (i) => date(r.data, i)
      : holdout
        ? (i) => date(r.data, i + input.length - r.out.length)
        : inputTick;
    const originalTitle = r.before ? "Transformed" : compare
      ? "First " + (r.block ?? 12) + " observations"
      : holdout
        ? "Actual · final " + r.out.length + " observations"
        : "Original";
    if (r.programs) plots.replaceChildren(labGraphs(r, original, fmt));
    const grouped = r.clusters ? clusterPlots(plots, r, input, alternate?.recipes ?? recipes) : null;
    if (r.overlay) {
      const [originalGraph, fit] = plots.children;
      fit.querySelector("svg").prepend(originalGraph.querySelector("path"));
      originalGraph.remove();
      labelAxes = [
        chart(
          fit,
          "Smoothed",
          r.out,
          outputTick,
          "overlay",
          r.times,
          (i) => "Original " + fmt(input[i]) + " · Smoothed " + fmt(r.out[i]),
        ),
      ];
      const raw = document.createElement("span");
      raw.className = "legend";
      raw.textContent = "Original";
      fit.querySelector(".legend").append(raw);
    } else {
      labelAxes = grouped
        ? grouped.axes
        : [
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
          ? "Second " + (r.block ?? 12) + " observations"
          : holdout
            ? "Previous " + r.out.length + " observations"
            : r.axis === "forecast"
              ? (r.forecastTitle ?? "Forecast") + " · next " + r.out.length + (r.out.length === 1 ? " period" : " periods")
              : r.predictor ?? (r.label + (r.axis ? " · " + axes[r.axis] : ""));
        labelAxes.push(
          chart(
            plots.lastElementChild,
            r.times ? "LOESS · elapsed time" : label,
            r.out,
            outputTick,
            "result",
            r.times,
            r.lower ? (i) => fmt(r.out[i]) + " · [" +
              fmt(r.lower[i]) + ", " + fmt(r.upper[i]) + "]" :
            r.folds ? (i) => {
              const [a,b,c,d] = r.folds[i];
              return "Train " + (a+1) + "–" + b + " · Test " + (c+1) + "–" + d;
            } : undefined,
          ),
        );
      }
    }
    $("#score").textContent = r.empty
      ? "No seasonal period detected"
      : r.score == null ? "" : r.label + " = " + fmt(r.score);
    $("#annotation").textContent = r.note || explanations[r.label] || "";
    const table = (label, row, tick) =>
      `<div class="table-wrapper"><table><caption>${label}</caption><thead><tr><th>${r.calendar ? "Date" : r.times ? "Elapsed time" : "Index"}</th><th>Value</th></tr></thead><tbody>${row.map((v, i) => `<tr><td data-value="${r.times?.[i] ?? i}">${tick(i)}</td><td data-value="${v}">${fmt(v)}</td></tr>`).join("")}</tbody></table></div>`;
    const details = $("#explorer details");
    function populate() {
      if (!details.open) return;
      const container = $("#data-table");
      container.innerHTML = grouped
        ? grouped.table()
        : table(originalTitle, original, originalTick) +
          (r.out
            ? table(
                holdout
                  ? "Forecast"
                  : compare
                    ? "Second " + (r.block ?? 12) + " observations"
                    : r.predictor ?? r.label,
                r.out,
                outputTick,
              )
            : "") +
          (r.lower ? table("Lower bound", r.lower, outputTick) + table("Upper bound", r.upper, outputTick) : "") +
          (r.folds ? ["Train start","Train end","Test start","Test end"].map((title,j)=>
            table(title,r.folds.map(f=>f[j]+(j%2===0?1:0)),outputTick)).join("") : "");
      container.dispatchEvent(new Event("gridready", { bubbles: true }));
    }
    details.ontoggle = populate;
    populate();
    const programs = r.programs ? null :
      !alternate && index === 0
        ? firstPrograms
        : source
            .querySelector("#programs-" + index)
            .content.querySelectorAll("code");
    tabs.querySelectorAll("code").forEach((code, i) => {
      if (r.programs) code.innerHTML = r.programs[i];
      else code.replaceWith(programs[i].cloneNode(true));
    });
    if (key === "catch22")
      featureCharts((alternate ?? guideExamples).features, r.data);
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
  // The static guide loads one method and dataset at a time. Each stop contains
  // the native Gannet output, Topcoat graph and the four matching programs.
  const adjust = $("#adjust");
  const strengths = new Map();
  async function enableSlider(request, base) {
    const methodIndex = method.selectedIndex;
    const data = active.data;
    const file = "steps-" + data + "-" + methodIndex;
    let settings;
    try {
      settings = await loadDataset(file);
    } catch {
      if (request === latest)
        status.textContent =
          "Couldn’t load adjustments. Showing the default setting.";
      return;
    }
    if (request !== latest) return;
    const { steps, param } = settings;
    const slider = $("#strength");
    const readout = adjust.querySelector("output");
    const labels = adjust.querySelectorAll("span");
    const format = (v) =>
      param === "span"
        ? Math.round(v * 100) + "%"
        : param === "alpha"
          ? v.toFixed(2)
          : String(v);
    adjust.querySelector("label").textContent = {
      span: "LOESS span",
      alpha: "Alpha · weight on the newest value",
      window: "Window size",
    }[param];
    labels[0].textContent = format(steps[0]);
    labels[1].textContent = format(steps.at(-1));
    slider.min = steps[0];
    slider.max = steps.at(-1);
    slider.step = steps[0];
    const current = strengths.get(base.label) ?? settings.default;
    slider.value = steps.includes(current) ? current : settings.default;
    adjust.hidden = false;
    slider.oninput = () => {
      const i = steps.indexOf(slider.valueAsNumber);
      const value = steps[i];
      strengths.set(base.label, value);
      const count =
        param === "span"
          ? Math.max(3, Math.ceil(value * settings.values.length))
          : value;
      readout.textContent =
        param === "alpha"
          ? format(value)
          : (param === "span" ? format(value) + " · " : "") +
            count +
            (count === 1 ? " observation" : " observations");
      slider.setAttribute("aria-valuetext", readout.textContent);
      active = settings.recipes[i];
      render(settings, i);
      const url = new URL(location.href);
      url.searchParams.set("example", base.label);
      url.searchParams.set(param, value);
      history.replaceState(history.state, "", url);
    };
    slider.oninput();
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
  const transforms = $("#transform-controls");
  function transformURL() {
    const url = new URL(location.href);
    for (const k of [...url.searchParams.keys()])
      if (k.startsWith("transform.") || k.startsWith("param.")) url.searchParams.delete(k);
    return url;
  }
  let latest = 0, syncSearch;
  async function choose(name, updateURL = true) {
    const request = ++latest;
    if (guideExamples.labs) cancelLab();
    if (transforms) {
      transforms.hidden = true;
      transforms.replaceChildren();
      $("#explorer").removeAttribute("data-invalid-transform");
      $("#explorer").removeAttribute("aria-busy");
      history.replaceState(history.state, "", transformURL());
      // Only retain one parameter grid with its highlighted code and SVGs.
      for (const k of cache.keys()) if (k.startsWith("steps-")) cache.delete(k);
    }
    if (adjust) {
      adjust.hidden = true;
      $("#strength").oninput = null;
    }
    let base = recipes[method.selectedIndex];
    const choices = catalog
      ? recipes.map((r) => r.data)
      : [base.data, ...base.choices, ...Object.keys(base.unavailable ?? {})];

    if (!choices.includes(name)) {
      const related = {
        co2: "co2_12",
        co2_12: "co2",
        elecdemand: "elecdemand_14",
        elecdemand_14: "elecdemand",
      }[name];
      name = choices.includes(related) ? related : base.data;
    }
    if (!updateURL && !requested && base.unavailable?.[name]) name = base.data;
    if (catalog) {
      method.selectedIndex = choices.indexOf(name);
      base = recipes[method.selectedIndex];
    }
    dataset.replaceChildren(
      ...choices.map((id) => new Option(
        metadata[id][0] + (id === "co2_12" && choices.includes("co2") ? " · 12 years" : "") +
          (base.unavailable?.[id] ? " · Why unavailable?" : ""),
        id,
      )),
    );
    dataset.value = name;
    status.textContent = "";
    const reason = base.unavailable?.[name];
    const panel = $("#compatibility");
    const explorer = $("#explorer");
    if (reason) {
      explorer.setAttribute("data-incompatible", "");
      panel.hidden = false;
      panel.querySelector("strong").textContent = base.label + " · " + metadata[name][0];
      panel.querySelector("p").textContent = reason;
      const button = panel.querySelector("button");
      const alternative = {
        "Box–Cox": "Yeo–Johnson",
        "Fit BoxCox": "Fit YeoJohnson",
        "Inverse box_cox": "Inverse yeo_johnson",
        "Adjusted rand index": "Silhouette score",
        "DTW nearest neighbor": "kmedoids",
        "Batch by year": "catch22",
      }[base.label];
      button.textContent = "Try " + (alternative ?? metadata[base.data][0]);
      button.onclick = () => {
        if (alternative) {
          method.selectedIndex = recipes.findIndex((r) => r.label === alternative);
          syncSearch?.(alternative);
          method.onchange();
        } else {
          dataset.value = base.data;
          dataset.onchange();
        }
      };
      const url = new URL(location.href);
      url.searchParams.set("example", base.label);
      url.searchParams.set("dataset", name);
      history.replaceState(history.state, "", url);
      if (key === "catch22") {
        try {
          const payload = await loadDataset(name);
          if (request !== latest) return;
          labelAxes = [];
          featureCharts(payload.features, name);
          resizeAxes();
        } catch {
          if (request === latest) $("#feature-context").textContent = "Couldn’t load these features.";
        }
      }
      return;
    }
    if (guideExamples.adjustable?.includes(method.selectedIndex)) {
      const file = "steps-" + name + "-" + method.selectedIndex;
      panel.hidden = true;
      explorer.removeAttribute("data-incompatible");
      explorer.setAttribute("data-invalid-transform", "");
      status.textContent = "Loading parameters…";
      let payload;
      try {
        payload = await loadDataset(file);
      } catch {
        if (request !== latest) return;
        status.textContent = "Couldn’t load parameters. Showing the default setting.";
        explorer.removeAttribute("data-invalid-transform");
      }
      if (request !== latest) return;
      if (payload) {
        status.textContent = "";
        const initial = new URLSearchParams();
        if (!updateURL)
          for (const field of payload.fields)
            if (params.has("transform." + field.key))
              initial.set(field.key, params.get("transform." + field.key));
        transformControls(transforms, payload, initial, (setting) => {
          if (request !== latest) return;
          explorer.toggleAttribute("data-invalid-transform", !!setting.error);
          if (!setting.error) {
            active = payload.recipes[setting.index];
            render(payload, setting.index);
          }
          const url = transformURL();
          url.searchParams.set("example", base.label);
          url.searchParams.set("dataset", name);
          for (const [k, v] of Object.entries(setting.params))
            url.searchParams.set("transform." + k, v);
          history.replaceState(history.state, "", url);
        });
        return;
      }
    }
    let alternate;
    if (name !== base.data) {
      if (guideExamples.labs) explorer.setAttribute("aria-busy", "true");
      else if (!updateURL) render(null, method.selectedIndex);
      status.textContent = "Loading " + metadata[name][0] + "…";
      if (key === "catch22") {
        $("#feature-guide").setAttribute("aria-busy", "true");
        $("#feature-context").textContent = status.textContent;
        $("#feature-source").value = name;
      }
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
    panel.hidden = true;
    explorer.removeAttribute("aria-busy");
    explorer.removeAttribute("data-incompatible");
    const index = alternate
      ? alternate.recipes.findIndex((r) => r.label === base.label)
      : method.selectedIndex;
    active = alternate ? alternate.recipes[index] : base;
    const spec = guideExamples.labs?.[base.label];
    if (spec) {
      const selected = active;
      const query = new URLSearchParams();
      if (!updateURL) {
        for (const [k,v] of params) if (k.startsWith("param.")) query.set(k.slice(6), v);
      }
      const paint = (row) => {
        if (request !== latest) return;
        active = row;
        render(alternate, index);
      };
      mountLab(transforms, spec, selected, alternate?.values ?? guideExamples.series[selected.data],
        query, paint, () => paint(selected));
      return;
    }
    render(alternate, index);
    if (updateURL || alternate || index !== 0) {
      const url = new URL(location.href);
      url.searchParams.set("example", base.label);
      if (adjust)
        for (const p of ["window", "span", "alpha"]) url.searchParams.delete(p);
      if (!catalog && (alternate || active.data === preferredDataset))
        url.searchParams.set("dataset", active.data);
      else url.searchParams.delete("dataset");
      history.replaceState(history.state, "", url);
    }
    if (adjust) await enableSlider(request, base);
  }
  const params = new URLSearchParams(location.search);
  const example = params.get("example");
  const preset =
    adjust && /^LOESS · (10|30|60)% span$/.exec(example || savedExample);
  const match = recipes.findIndex(
    (recipe) => recipe.label === (preset ? "LOESS" : example),
  );
  const selected =
    match >= 0 ? match : recipes.findIndex((r) => r.label === savedExample);
  method.selectedIndex = Math.max(0, selected);
  active = recipes[method.selectedIndex];
  if (adjust) {
    if (preset) strengths.set("LOESS", Number(preset[1]) / 100);
    for (const param of ["window", "alpha", "span"]) {
      if (params.has(param))
        strengths.set(active.label, Number(params.get(param)));
    }
  }
  // A shared link overrides the preference for this page only. The dataset
  // catalog also encodes its selection in the example name.
  const requested =
    params.get("dataset") || (catalog && match >= 0 ? active.data : null);
  if (
    requested &&
    (catalog
      ? recipes.some((r) => r.data === requested)
      : [active.data, ...active.choices, ...Object.keys(active.unavailable ?? {})].includes(requested) ||
        (requested === "elecdemand" && active.choices.includes("elecdemand_14")))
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
  if (key === "catch22") {
    const picker = $("#feature-source");
    const names = new Set(recipes.flatMap((r) => [r.data, ...r.choices]));
    for (const name of names) {
      picker.add(
        new Option(
          metadata[name][0] + (name === "co2_12" ? " · 12 years" : ""),
          name,
        ),
      );
    }
    $("#feature-controls").hidden = false;
    picker.onchange = () => {
      preferredDataset = picker.value;
      const accepts = (r) =>
        r.data === preferredDataset || r.choices.includes(preferredDataset);
      if (!accepts(recipes[method.selectedIndex]))
        method.selectedIndex = recipes.findIndex(accepts);
      try {
        localStorage.setItem(preferenceKey, preferredDataset);
      } catch {}
      method.onchange();
    };
  }
  choose(preferredDataset, false);
  // Topcoat's compact search_select uses the native options as its source.
  function searchableMethod() {
    if (
      catalog ||
      recipes.length < 10 ||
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
    syncSearch = mountSearchSelect(root, true);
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
