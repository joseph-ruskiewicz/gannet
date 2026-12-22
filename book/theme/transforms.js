// Static transform grids and live examples share the same field and reset behavior.
function transformControls(panel, payload, query, show) {
  const { fields, settings } = payload;
  const names = {
    css: "Conditional sum of squares",
    "css-mle": "CSS then maximum likelihood",
    aic: "AIC",
    bic: "BIC",
    mad: "Median absolute deviation",
    zscore: "Local z-score",
    hampel: "Hampel",
    stl: "STL",
    dtw: "Dynamic time warping",
    euclidean: "Euclidean",
    pelt: "PELT",
    binary: "Binary segmentation",
    fixed: "Fixed λ",
    mle: "Maximum likelihood",
    pearsonr: "Pearson correlation",
    guerrero: "Guerrero",
    uniform: "Uniform",
    normal: "Normal",
    additive: "Additive",
    multiplicative: "Multiplicative",
  };
  const defaults = Object.fromEntries(fields.map((f) => [f.key, f.default]));
  const state = { ...defaults };
  const widgets = [];
  function add(parent, tag, text) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    parent.append(el);
    return el;
  }
  function button(parent, text, action) {
    const b = add(parent, "button", text);
    b.type = "button";
    b.onclick = action;
    return b;
  }
  panel.replaceChildren();
  const controls = add(panel, "div");
  controls.className = "parameter-row";
  for (const { key, title, kind, options, when, visible, fixed } of fields) {
    if (fixed) continue;
    const group = add(controls, "div");
    const label = add(group, "label", title);
    const id = "transform-" + key;
    label.htmlFor = id;
    const row = add(group, "div");
    const update = (value) => {
      state[key] = value;
      refresh();
    };
    const supplied = query?.get(key);
    if (supplied != null) {
      const value = options.find((v) => String(v) === supplied);
      if (value !== undefined) state[key] = value;
    }
    let sync;
    if (kind === "range") {
      const readout = add(label, "output");
      readout.htmlFor.add(id);
      const range = add(row, "input");
      range.type = "range";
      range.id = id;
      range.min = 0;
      range.max = options.length - 1;
      range.oninput = () => update(options[range.value]);
      sync = (value) => {
        range.value = options.indexOf(value);
        readout.value = key === "lambda" ? value.toFixed(1) : value;
        range.setAttribute("aria-valuetext", readout.value);
      };
    } else if (kind === "toggle") {
      label.removeAttribute("for");
      label.id = id;
      row.setAttribute("role", "group");
      row.setAttribute("aria-labelledby", id);
      const buttons = options.map((v) =>
        button(row, names[v], () => update(v)),
      );
      sync = (value) =>
        buttons.forEach((b, i) =>
          b.setAttribute("aria-pressed", options[i] === value),
        );
    } else {
      const step = kind === "step" || key === "period";
      function arrow(direction) {
        const b = button(row, direction < 0 ? "−" : "+", () =>
          update(options[options.indexOf(state[key]) + direction]),
        );
        b.setAttribute(
          "aria-label",
          (direction < 0 ? "Decrease " : "Increase ") + title,
        );
        return b;
      }
      const prev = step && arrow(-1);
      const select = add(row, "select");
      select.dataset.slot = "select";
      select.id = id;
      for (const v of options) {
        const title = key === "period" && v === 0 ? "None" : (names[v] ?? v);
        select.add(new Option(title, v));
      }
      select.onchange = () => update(options[select.selectedIndex]);
      const next = step && arrow(1);
      sync = (value) => {
        select.value = value;
        if (step) {
          prev.disabled = value === options[0];
          next.disabled = value === options.at(-1);
        }
      };
    }
    widgets.push(() => {
      group.hidden =
        (!!when && state.estimator !== when) ||
        (visible && !visible.slice(1).includes(state[visible[0]])) ||
        false;
      if (!group.hidden) sync(state[key]);
    });
  }
  button(controls, "Reset parameters", () => {
    Object.assign(state, defaults);
    refresh();
  });
  const reason = add(panel, "div");
  reason.setAttribute("role", "status");
  function refresh() {
    widgets.forEach((sync) => sync());
    const setting = settings
      ? settings.find(({ params }) =>
          Object.entries(params).every(([key, value]) => state[key] === value),
        )
      : { params: { ...state } };
    reason.hidden = !setting.error;
    reason.textContent = setting.error
      ? "Why unavailable? " + setting.error
      : "";
    show(setting);
  }
  panel.hidden = false;
  refresh();
}
