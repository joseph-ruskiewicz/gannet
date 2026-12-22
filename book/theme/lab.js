// Both the examples and the worker receive values from these same whitelisted fields.
function labFields(spec, input, row) {
  const period = input.period;
  const defaults = {
    ...input,
    initial:
      spec.key.endsWith("Search seasonal periods") && period >= 48 ? 96 : 48,
    half: Math.max(2, Math.floor(period / 2)),
    ...spec.defaults[row.data],
  };
  const periods = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 24, 26, 28, 30,
    36, 48, 52, 60, 96, 168, 336, 365,
  ];
  const scaled = (v) =>
    v == null
      ? []
      : [0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 10].map((m) =>
          Number((m * v).toPrecision(7)),
        );
  const lists = {
    periods,
    optional: [0, ...periods],
    windows: [1, ...periods],
    widths: scaled(defaults.width),
    penalties: scaled(defaults.penalty),
  };
  return spec.fields.map((field) => {
    const value =
      spec.defaults[row.data]?.[field.key] ??
      defaults[field.default] ??
      field.default;
    const options = lists[field.options] ?? field.options;
    if (value == null || typeof options === "string")
      throw Error("Missing field " + field.key);
    return {
      ...field,
      default: value,
      options: options.includes(value)
        ? options
        : [...options, value].sort((a, b) => a - b),
      fixed: field.key === "size" && row.data.startsWith("cbf_"),
    };
  });
}
function labRequest(spec, input, row, fields, state) {
  const cbf = row.data.startsWith("cbf_");
  const seed = row.data === "cbf_7" ? 7 : 13;
  const args = fields.map((f) =>
    f.typ === "choice" ? f.options.indexOf(state[f.key]) : state[f.key],
  );
  const code = spec.programs.map((source, index) => {
    const rs = index < 2;
    const vars = {};
    for (const f of fields) {
      const v = state[f.key];
      if (rs && f.rustImports) source = f.rustImports[v] + source;
      vars[f.key] =
        f.typ === "choice"
          ? f.literals[v][rs ? 0 : 1]
          : f.typ === "f64" && Number.isInteger(v)
            ? v.toFixed(1)
            : String(v);
    }
    vars.source = rs ? "let y = " + input.rs + ";" : "y = " + input.py;
    if ((index === 1 || index === 3) && !source.includes("$signals")) {
      if (input.rsFrame) {
        if (rs) {
          vars.source = "let df = " + input.rsFrame + ";";
        } else {
          const frame = input.pyFrame.replace(/^gd\.(\w+\(\))\.to_polars\(\)/, "gp.datasets.$1");
          vars.source = "df = " + frame;
          if (!source.includes("import gannet_ts.polars as gp"))
            source = "import gannet_ts.polars as gp\n" + source;
        }
      } else if (rs) {
        source = "use polars::prelude::df;\n" + source;
        vars.source += '\nlet df = df!("y" => y)?;';
      } else {
        if (!source.includes("import polars as pl")) source = "import polars as pl\n" + source;
        vars.source += '\ndf = pl.DataFrame({"y": y})';
      }
    }
    if (spec.key.startsWith("causality/"))
      vars.source += rs
        ? "\nlet x: Vec<f64> = " + input.xrs + ";"
        : "\nx = " + input.xpy;
    if (cbf) {
      vars.source = rs
        ? "let d = gannet::datasets::cbf(5, " + seed + ");"
        : "d = gd.cbf(5, seed=" + seed + ")";
      vars.signals = rs ? "\nlet signals = d.x;" : "\nsignals = d.x";
      if (spec.key.endsWith("Adjusted rand index"))
        vars.signals += rs ? "\nlet truth = d.y;" : "\ntruth = d.y";
    } else {
      vars.signals = rs
        ? "\nlet signals: Vec<Vec<f64>> = y.chunks_exact($size).map(|s|s.to_vec()).collect();"
        : "\nsignals = y[:len(y)//$size*$size].reshape(-1, $size)";
    }
    if (input.pyFrame) {
      if (index === 0)
        vars.source = vars.source.replace(/\[\.\.(\d+)\]\.to_vec\(\)/, ".slice(0..$1)?");
      if (index === 2 && spec.key.startsWith("metrics/")) {
        source = source.replace(
          "cut = len(y) - $hold\nactual, pred = y[cut:], y[cut - $hold:cut]",
          "train, actual = y.train_test_split($hold)\npred = train[-$hold:].to_numpy()",
        ).replace("y[:cut]", "train");
      }
      if (index === 0 && spec.key.startsWith("metrics/")) {
        source = source.replace(
          "let cut = y.len() - $hold;\n    let actual = &y[cut..];\n    let pred = &y[cut - $hold..cut];",
          "let (train, test) = y.train_test_split($hold)?;\n    let actual = &test[..];\n    let pred = &train[train.len() - $hold..];",
        ).replace("&y[..cut]", "&train");
      }
      if (!rs && (source.includes("$signals") || (index === 2 && source.includes(".reshape("))))
        vars.source += ".to_numpy()";
      if (input.fixedPeriod && state.period === input.period && state.period > 0) {
        if (index === 2 && /^(stl|seasonal_decompose|baselines|holt_winters|theta|auto_arima|stl_forecast)\//.test(spec.key))
          source = source.replace("(y, $period, ", "(y, ").replace(", period=$period", "");
        if (index === 0 && spec.key.startsWith("stl/"))
          source = source.replace("StlOpts::new($period)", "StlOpts::new(y.seasonal_period()?)");
      }
    }
    // Choice literals can themselves refer to a field (for example a lag list).
    for (let i = 0; i < 2; i++)
      source = source.replace(/\$(\w+)/g, (_, k) => vars[k]);
    if (index === 3 && !source.includes("gd."))
      source = source.replace("import gannet_ts.datasets as gd\n", "");
    return rs ? source.replace(/\nlet /g, "\n    let ") : source;
  });
  return { key: spec.key, dataset: row.data, args, code };
}
function labInvalid(key, p, y) {
  const n = y.length,
    page = key.split("/")[0];
  if (p.season < 7 || p.w1 < 7 || p.w2 < 7)
    return "Each seasonal smoother needs an odd window of at least 7. Choose 7 or more so the local fit has enough seasonal observations.";
  if (p.short >= p.long)
    return "Use distinct periods for the two cycles. Choose a short cycle smaller than the long one.";
  const cycle = p.long ?? p.period;
  if (
    2 * cycle > n &&
    ([
      "stl",
      "seasonal_decompose",
      "stl_forecast",
      "holt_winters",
      "theta",
      "seasonality_tests",
    ].includes(page) ||
      p.method === "stl")
  )
    return (
      "Two cycles require " +
      2 * cycle +
      " observations. This series has " +
      n +
      ". Choose a period of " +
      Math.floor(n / 2) +
      " or less."
    );
  if (cycle && p.mode === "Multiplicative" && y.some((v) => v <= 0))
    return "Multiplicative seasonality needs positive observations. This series contains zeros or negatives. Choose additive seasonality.";
  if (page === "holt_winters" && p.trend) {
    if (p.trend === "Off" && (p.damped === "On" || p.beta !== "Auto"))
      return "Damping and β act on a trend. Enable the trend, or turn damping off and set β to Auto.";
    if (p.damped === "Off" && p.phi !== "Auto")
      return "The damping factor φ controls a damped trend. Enable damping or set φ to Auto.";
    if (!cycle && p.gamma !== "Auto")
      return "The γ weight updates the seasonal component. Choose a seasonal period or set γ to Auto.";
  }
  if (p.ddof >= (p.window ?? n))
    return "The variance divisor must be positive. Use fewer degrees of freedom than observations in each window.";
  if (p.window > n && page === "descriptive")
    return (
      "No full rolling window fits in " +
      n +
      " observations. Reduce the window size."
    );
  if (p.lags >= n - (p.offset ?? 0) || p.offset >= n)
    return "The offset and lags leave no overlapping observations. Reduce the lag count or offset.";
  if (p.fitted >= p.lags)
    return "The Ljung–Box test needs positive degrees of freedom. Use more lags than fitted parameters.";
  if (p.segment > n)
    return (
      "A full segment needs " +
      p.segment +
      " observations. Choose a segment no longer than " +
      n +
      "."
    );
  if (p.overlap >= p.segment)
    return "Each Welch segment must advance by at least one observation. Reduce the overlap below the segment length.";
  if (2 * p.min_size > n)
    return (
      "A change point needs room for two segments. Reduce the minimum segment length to " +
      Math.floor(n / 2) +
      " or less."
    );
  if (2 * p.hold > n)
    return (
      "The holdout and the preceding forecast block must both fit. Choose at most " +
      Math.floor(n / 2) +
      " observations."
    );
  if (page === "metrics" && p.period >= n - p.hold)
    return "Scaling needs a pair of training observations one period apart. Shorten the period or holdout.";
  if (p.initial + p.gap + p.steps > n)
    return (
      "A complete fold needs " +
      (p.initial + p.gap + p.steps) +
      " observations including the gap. Only " +
      n +
      " are available. Shorten training, gap or horizon."
    );
  if (p.first && p.first === cycle)
    return "These candidates are identical. Select two distinct seasonal periods to compare.";
  if (p.first && Math.max(p.first, cycle) > p.initial)
    return "Seasonal naive needs at least one cycle in the first training fold. Increase the training size or reduce the candidate periods.";
  if (p.harmonics * 2 > cycle)
    return (
      "Higher harmonics repeat frequencies already represented. Choose at most " +
      Math.floor(cycle / 2) +
      " harmonics for this period."
    );
  if (
    p.lag >= n ||
    (p.lag + p.steps >= n && /Direct forecast|Multi output forecast/.test(key))
  )
    return "The chosen lag leaves too few training targets. Reduce the lag or forecast horizon.";
  if (
    p.recent &&
    ((p.recent === "1" && p.lag === 1) ||
      (p.recent === "1 and 2" && p.lag <= 2))
  )
    return "This lag is already in the recent lag list. Remove the duplicate predictor or choose a longer lag.";
  if (2 * p.length > n)
    return (
      "Two complete comparison blocks need " +
      2 * p.length +
      " samples. Reduce the block length."
    );
  if (page === "clustering") {
    const rows = Array.isArray(y[0]) ? n : Math.floor(n / p.size);
    if (p.count > rows)
      return (
        "Only " +
        rows +
        " complete signals are available. Choose fewer clusters or shorter signals."
      );
    if (p.count === rows && key.includes("Silhouette"))
      return "With one signal per cluster there are no within-cluster distances to compare. Reduce the cluster count.";
    if (p.neighbors > 12)
      return "The training set contains 12 labeled signals. Choose 12 or fewer neighbors.";
  }
  if (
    page === "arima" &&
    p.orderd +
      (p.orderD || 0) * (cycle || 0) +
      Math.max(p.orderp, p.orderq) +
      (cycle || 0) * Math.max(p.orderP || 0, p.orderQ || 0) >=
      n
  )
    return "Differencing and seasonal lags consume the available history. Reduce a seasonal order or shorten the cycle.";
  if (cycle > n && ["baselines", "auto_arima"].includes(page))
    return "There is less than one full cycle in this series. Reduce the seasonal period.";
}

// The bundle is a classic script, so the same worker runs from a local file or Pages.
let labBundle,
  labWorker,
  labBusy,
  labDelay,
  labSerial = 0;
function cancelLab() {
  labSerial++;
  clearTimeout(labDelay);
  if (labBusy) labWorker?.terminate();
  if (labBusy) labWorker = null;
  labBusy = false;
}
function labThread() {
  self.onmessage = ({ data }) => {
    if (data.engine) {
      wasm_bindgen.initSync({
        module: Uint8Array.from(atob(data.engine), (c) => c.charCodeAt(0)),
      });
      return;
    }
    try {
      const { key, dataset, args, code } = data;
      const value = JSON.parse(wasm_bindgen.run(key, dataset, args));
      if (!value.error)
        value.programs = code.map((c, i) =>
          wasm_bindgen.highlight(i < 2 ? "rust" : "python", c),
        );
      self.postMessage(value);
    } catch {
      self.postMessage({
        trap: true,
        error:
          "Gannet could not compute this setting. Try a shorter window or a simpler model.",
      });
    }
  };
}
async function labCalculate(request, done) {
  const id = labSerial;
  if (!labBundle)
    labBundle = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "theme/lab-engine.js";
      script.onload = resolve;
      script.onerror = reject;
      document.head.append(script);
    });
  try {
    await labBundle;
    if (id !== labSerial) return;
    if (!labWorker) {
      const url = URL.createObjectURL(
        new Blob([guideEngine[0], "\n(", labThread.toString(), ")();"], {
          type: "text/javascript",
        }),
      );
      labWorker = new Worker(url);
      URL.revokeObjectURL(url);
      labWorker.postMessage({ engine: guideEngine[1] });
    }
    labBusy = true;
    labWorker.onmessage = ({ data }) => {
      if (id !== labSerial) return;
      if (data.trap) cancelLab();
      labBusy = false;
      done(data);
    };
    labWorker.onerror = () => {
      if (id === labSerial) {
        cancelLab();
        done({ offline: true });
      }
    };
    labWorker.postMessage(request);
  } catch {
    if (id === labSerial) done({ offline: true });
  }
}
function labFinish(spec, base, y, p, response) {
  const page = spec.key.split("/")[0];
  if (response.error) {
    const hint =
      {
        arima:
          "Reduce p or q, or try conditional sum of squares (CSS). Large orders leave fewer observations to estimate each coefficient.",
        auto_arima:
          "Try smaller search limits or CSS. Some candidate models fail to converge.",
        regression:
          "Reduce the lag or add a ridge penalty to stabilize the fit.",
        holt_winters:
          "Set smoothing weights to Auto or remove the seasonal component.",
        stl: "Use an odd trend window longer than the seasonal period or select Auto.",
        clustering: "Try fewer clusters, a different seed or shorter signals.",
      }[page] ?? "Reset the parameters to try the dataset defaults.";
    return { error: response.error + " " + hint };
  }
  const r = {
    label: base.label,
    data: base.data,
    axis: base.axis,
    note: spec.note,
    ...response,
  };
  if (
    base.data === "lynx" ||
    base.data === "nile" ||
    base.data === "sunspots"
  ) {
    if (p.period || p.long)
      r.note +=
        " Annual observations have no fixed seasonal period. Treat this cycle as exploratory.";
  }
  if (p.lag && p.lag > y.length / 3)
    r.note +=
      " This lag uses more than a third of the sample. Check the fit on held-out observations.";
  if (p.orderd === 2 && page === "arima")
    r.note +=
      " Check whether a single difference already stabilizes the series.";
  if (r.df)
    r.note +=
      " Degrees of freedom = " +
      r.df +
      ". Approximate p-value = " +
      r.probability.toPrecision(4) +
      ".";
  if (base.data === "gasoline" && p.period === 52)
    r.note += " A year is approximately 52 weeks.";
  if (p.trend !== "Auto" && page === "stl" && Number(p.trend) <= p.period)
    r.note +=
      " A short trend window may absorb seasonal variation. Compare with Auto.";
  if (p.period === 0 && p.mode)
    r.note += " Choose a nonzero period to apply the seasonal model.";
  if (
    page === "arima" &&
    base.note?.includes("converge") &&
    Object.entries(spec.defaults[base.data]).every(
      ([key, value]) => key === "steps" || p[key] === value,
    )
  )
    r.note += " " + base.note;
  if (page === "arima") {
    const seasonal = p.period
      ? " × (" +
        [p.orderP, p.orderD, p.orderQ].join(", ") +
        ")[" +
        p.period +
        "]"
      : "";
    r.forecastTitle =
      (base.label === "ARIMAX" ? "ARIMAX" : "ARIMA") +
      "(" +
      [p.orderp, p.orderd, p.orderq].join(", ") +
      ")" +
      seasonal;
  }
  if (page === "croston") r.forecastTitle = p.variant;
  if (page === "stl_forecast") r.forecastTitle = "STL + " + p.model;
  if (page === "theta")
    r.forecastTitle = p.dynamic === "On" ? "Dynamic Theta" : "Theta";
  if (page === "causality") {
    r.out = base.out;
    r.predictor = base.predictor;
    r.note = base.note + " " + r.note;
  }
  if (page === "distances") {
    r.block = p.length;
    if (r.axis === "block") r.predictor = "Distance from the first block";
  }
  if (page === "spectral") {
    r.spacing = p.fs / (p.segment || y.length);
    if (r.axis === "frequency")
      r.predictor = r.label + " · cycles per time unit";
  }
  if (r.candidates) {
    r.empty = !r.candidates.length;
    if (!r.empty) r.score = r.candidates[0];
    r.note = r.empty
      ? ""
      : "Candidate periods in observations, strongest first: " +
        r.candidates.join(", ") +
        ".";
  }
  if (r.empty)
    r.note =
      "No peak in the detrended autocorrelation met the detection threshold. Increase the search limit or try another series.";
  if (r.changes) {
    r.note = r.changes.length
      ? r.note +
        " Changes at observation " +
        r.changes.map((i) => i + 1).join(", ") +
        "."
      : "No split improved the fit enough to offset the penalty. Try a lower penalty or shorter minimum segment.";
    r.score = r.changes.length;
  }
  if (r.labels) {
    const width = base.clusters.window ? p.size : null;
    const rows = width
      ? r.labels.map((_, i) => y.slice(i * width, (i + 1) * width))
      : y;
    const centers =
      r.centers ??
      (r.indices
        ? r.indices.map((i) => rows[i])
        : [0, 1, 2].map((k) => {
            const members = rows.filter((_, i) => r.labels[i] === k);
            return rows[0].map(
              (_, j) => members.reduce((a, v) => a + v[j], 0) / members.length,
            );
          }));
    if (
      centers.some(
        (c, k) => !r.labels.includes(k) || c.some((v) => !Number.isFinite(v)),
      )
    )
      return {
        error:
          "A group has no usable center. Reduce the number of clusters or change the seed or neighbor count.",
      };
    r.clusters = {
      truth: base.clusters.truth,
      window: width,
      kind: base.clusters.kind,
      labels: r.labels,
      centers,
      indices: r.indices,
    };
    r.standardized = base.standardized;
  }
  if (r.lower) {
    const missing = [...r.lower, ...r.upper].some((v) => !Number.isFinite(v));
    if (missing) {
      delete r.lower;
      delete r.upper;
      r.note +=
        " The fitted model cannot estimate interval bounds here. Try a shorter horizon or a longer training series.";
    } else
      r.note +=
        page === "metrics"
          ? " Shading shows the interval being scored."
          : " Shading shows the " + p.level + " prediction interval.";
  }
  if (r.score === null && !r.empty)
    return {
      error:
        page === "metrics"
          ? "The metric is undefined for these observations. Check for zeros in the denominator or choose another holdout."
          : "The statistic is undefined for this sample. Reduce the lag or period to leave more independent observations.",
    };
  if (
    r.out &&
    (!r.out.some(Number.isFinite) ||
      (r.axis === "forecast" && r.out.includes(null)))
  )
    return {
      error:
        "The calculation produced no usable result at these settings. Reduce the window, horizon or model order.",
    };
  if (r.out?.includes(null) && page === "diagnostics")
    r.note +=
      " Gaps mark scores with zero local variability. A wider window may help.";
  return r;
}

function mountLab(panel, spec, base, values, query, paint, fallback) {
  const input = guideExamples.inputs[base.data];
  const fields = labFields(spec, input, base);
  const explorer = document.querySelector("#explorer");
  const status = document.querySelector("#dataset-status");
  const unsupported = fields.find(
    (f) =>
      query.has(f.key) &&
      !f.options.some((v) => String(v) === query.get(f.key)),
  );
  let first = true;
  transformControls(panel, { fields }, query, ({ params }) => {
    cancelLab();
    const reason = panel.querySelector('[role="status"]');
    const url = new URL(location.href);
    for (const key of [...url.searchParams.keys()])
      if (key.startsWith("param.")) url.searchParams.delete(key);
    url.searchParams.set("example", base.label);
    url.searchParams.set("dataset", base.data);
    for (const f of fields)
      if (!f.fixed && params[f.key] !== f.default)
        url.searchParams.set("param." + f.key, params[f.key]);
    history.replaceState(history.state, "", url);
    explorer.setAttribute("data-invalid-transform", "");
    const explain = (msg) => {
      explorer.removeAttribute("aria-busy");
      explorer.setAttribute("data-invalid-transform", "");
      status.textContent = "";
      reason.hidden = false;
      reason.textContent = "Why unavailable? " + msg;
    };
    if (first && unsupported) {
      first = false;
      return explain(
        "This link uses an unsupported value for " +
          unsupported.title +
          ". Select a listed value or reset parameters to use the dataset defaults.",
      );
    }
    first = false;
    const invalid = labInvalid(spec.key, params, values);
    if (invalid) return explain(invalid);
    explorer.removeAttribute("data-invalid-transform");
    explorer.setAttribute("aria-busy", "true");
    status.textContent = "Calculating…";
    const request = labRequest(spec, input, base, fields, params);
    labDelay = setTimeout(
      () =>
        labCalculate(request, (response) => {
          status.textContent = "";
          explorer.removeAttribute("aria-busy");
          if (response.offline) {
            panel.hidden = true;
            explorer.removeAttribute("data-invalid-transform");
            fallback();
            status.textContent =
              "Interactive calculations couldn’t load. Showing the original example.";
            return;
          }
          const row = labFinish(spec, base, values, params, response);
          if (row.error) return explain(row.error);
          explorer.removeAttribute("data-invalid-transform");
          paint(row);
        }),
      60,
    );
  });
}

// Preserve the guide's plot DOM so the same keyboard, tooltip and table code applies.
function labGraphs(r, original, fmt) {
  const fragment = document.createDocumentFragment();
  function domain(rows, bars = false) {
    let low = bars ? 0 : Infinity,
      high = bars ? 0 : -Infinity;
    for (const row of rows)
      for (const v of row)
        if (Number.isFinite(v)) {
          low = Math.min(low, v);
          high = Math.max(high, v);
        }
    const pad = (high - low) * 0.06 || Math.max(Math.abs(low) * 0.05, 1);
    return [low - pad, high + pad];
  }
  function plot(rows, limits, { band, bars, changes } = {}) {
    const n = rows[0].length;
    const [lo, hi] = limits;
    const x = (i) => (100 * (i + 0.5)) / n;
    const y = (v) => (100 * (hi - v)) / (hi - lo);
    const point = (v, i) => x(i).toFixed(4) + "," + y(v).toFixed(4);
    let svg = "",
      ticks = "",
      grid = "";
    for (let i = 0; i < 3; i++) {
      ticks +=
        '<span data-chart="tick" style="top:' +
        50 * i +
        '%">' +
        fmt(hi - (i * (hi - lo)) / 2) +
        "</span>";
      grid += '<div data-chart="grid-line" style="top:' + 50 * i + '%"></div>';
    }
    if (band) {
      const points = [...r.upper.map(point), ...r.lower.map(point).reverse()];
      svg +=
        '<polygon points="' +
        points.join(" ") +
        '" fill="currentColor" opacity="0.17"/>';
    }
    if (changes)
      for (const i of changes)
        svg +=
          '<line x1="' +
          x(i) +
          '" x2="' +
          x(i) +
          '" y1="0" y2="100" stroke="var(--teal)" stroke-dasharray="4 2" vector-effect="non-scaling-stroke"/>';
    for (const row of rows) {
      let d = "",
        move = true;
      row.forEach((v, i) => {
        if (!Number.isFinite(v)) {
          move = true;
          return;
        }
        if (bars || n === 1) {
          const width = Math.min(75 / n, 8);
          const a = y(v),
            b = bars ? y(0) : a + 3;
          svg +=
            '<rect data-chart="bar" x="' +
            (x(i) - width / 2) +
            '" y="' +
            Math.min(a, b) +
            '" width="' +
            width +
            '" height="' +
            Math.abs(a - b) +
            '"/>';
        } else {
          d += (move ? "M" : "L") + point(v, i);
          if (move && !Number.isFinite(row[i + 1])) d += "l0.01,0";
          move = false;
        }
      });
      if (d)
        svg +=
          '<path data-chart="line" d="' +
          d +
          '" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" vector-effect="non-scaling-stroke"/>';
    }
    const graph = document.createElement("div");
    graph.className = "graph";
    graph.innerHTML =
      '<div data-chart="value-axis" aria-hidden="true">' +
      ticks +
      "</div>" +
      '<div data-chart="plot" tabindex="0" role="slider" aria-valuemin="1" aria-valuemax="' +
      n +
      '" aria-valuenow="1">' +
      grid +
      '<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">' +
      svg +
      "</svg>" +
      '<output hidden aria-hidden="true"></output></div><div data-chart="category-axis" aria-hidden="true"></div>';
    fragment.append(graph);
  }
  if (r.clusters) {
    const { window: w, labels, centers } = r.clusters;
    const rows = labels.map((_, i) => {
      const values = w ? original.slice(i * w, (i + 1) * w) : original[i];
      if (!r.standardized) return values;
      const mean = values.reduce((a, b) => a + b, 0) / values.length;
      const sd = Math.sqrt(
        values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length,
      );
      return values.map((v) => (sd ? (v - mean) / sd : 0));
    });
    const limits = domain([...rows, ...centers]);
    centers.forEach((center, i) =>
      plot([...rows.filter((_, j) => labels[j] === i), center], limits),
    );
  } else {
    const paired = ["compare", "holdout"].includes(r.axis);
    const bars = ["block", "fold"].includes(r.axis);
    const bounds = r.lower ? [r.lower, r.upper] : [];
    const limits =
      r.out && domain([r.out, ...bounds, ...(paired ? [original] : [])], bars);
    plot([original], paired ? limits : domain([original]), {
      changes: r.changes,
    });
    if (r.out) plot([r.out], limits, { bars, band: r.lower });
  }
  return fragment;
}
