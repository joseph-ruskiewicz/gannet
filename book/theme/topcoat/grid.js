// Topcoat Grid with local sorting and filtering for static HTML pages.
(() => {
  function resizeControls(form) {
    const table = form.querySelector("table");
    const widths = new Map();
    const headers = [...table.querySelectorAll("th")];
    function setWidth(th, value) {
      const width = Math.max(64, Math.min(800, Math.round(value)));
      widths.set(th.dataset.col, width);
      const sizes = headers.map(
        (h) => widths.get(h.dataset.col) ?? h.offsetWidth,
      );
      table.style.tableLayout = "fixed";
      table.style.width = sizes.reduce((a, b) => a + b, 0) + "px";
      headers.forEach((h, i) => (h.style.width = sizes[i] + "px"));
      th.querySelector("[role=separator]").setAttribute("aria-valuenow", width);
      table
        .querySelectorAll("td")
        .forEach((td) => (td.style.overflow = "hidden"));
    }

    for (const th of headers.filter((h) => h.hasAttribute("data-col"))) {
      th.style.position = "relative";
      const handle = document.createElement("span");
      handle.tabIndex = 0;
      handle.setAttribute("role", "separator");
      handle.setAttribute("aria-label", "Resize " + th.textContent.trim());
      handle.setAttribute("aria-orientation", "vertical");
      handle.setAttribute("aria-valuemin", 64);
      handle.setAttribute("aria-valuemax", 800);
      handle.setAttribute("aria-valuenow", th.offsetWidth);
      handle.style.cssText =
        "position:absolute;right:0;top:15%;height:70%;width:12px;cursor:col-resize;touch-action:none;border-right:2px solid var(--rule)";
      th.append(handle);
      handle.onkeydown = (e) => {
        if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
        e.preventDefault();
        setWidth(th, th.offsetWidth + (e.key === "ArrowLeft" ? -16 : 16));
      };
      handle.onpointerdown = (e) => {
        const start = th.offsetWidth - e.clientX;
        handle.setPointerCapture(e.pointerId);
        handle.onpointermove = (event) => setWidth(th, start + event.clientX);
        handle.onlostpointercapture = () => (handle.onpointermove = null);
      };
      if (widths.has(th.dataset.col)) setWidth(th, widths.get(th.dataset.col));
    }
  }

  const collator = new Intl.Collator("en", {
    numeric: true,
    sensitivity: "base",
  });
  function compare(a, b) {
    const numeric = (value) => Number(value.replace(/[\s,×%]/g, ""));
    const x = numeric(a),
      y = numeric(b);
    return Number.isFinite(x) && Number.isFinite(y)
      ? x - y
      : collator.compare(a, b);
  }

  function mount(wrapper) {
    const table = wrapper.querySelector("table");
    const body = table.tBodies[0];
    if (!body || (!table.caption && body.rows.length < 10)) return;
    const label =
      table.caption?.textContent || table.tHead.rows[0].cells[0].textContent;
    wrapper.classList.add("tf-scroll_area");
    wrapper.tabIndex = 0;
    wrapper.setAttribute("role", "region");
    wrapper.setAttribute("aria-label", label + " table");
    const rows = [...body.rows];
    const form = document.createElement("form");
    form.dataset.slot = "data-grid";
    const search = document.createElement("input");
    search.type = "search";
    search.name = "q";
    search.placeholder = "Filter rows";
    search.setAttribute("aria-label", "Filter " + label + " rows");
    const count = document.createElement("output");
    wrapper.before(form);
    form.append(search, count, wrapper);
    form.onsubmit = (e) => e.preventDefault();
    search.oninput = () => {
      const term = search.value.trim().toLowerCase();
      let n = 0;
      for (const row of rows) {
        row.hidden = !row.textContent.toLowerCase().includes(term);
        if (!row.hidden) n++;
      }
      count.value = n + " of " + rows.length + " rows";
    };
    search.oninput();
    const headers = [...table.tHead.rows[0].cells];
    headers.forEach((th, i) => {
      th.dataset.col = i;
      th.scope = "col";
      const button = document.createElement("button");
      button.type = "button";
      button.name = "order";
      button.append(...th.childNodes);
      th.append(button);
      button.onclick = () => {
        const desc = th.getAttribute("aria-sort") === "ascending";
        headers.forEach((h) => h.removeAttribute("aria-sort"));
        th.setAttribute("aria-sort", desc ? "descending" : "ascending");
        rows.sort(
          (a, b) =>
            (desc ? -1 : 1) *
            compare(
              a.cells[i].dataset.value ?? a.cells[i].textContent,
              b.cells[i].dataset.value ?? b.cells[i].textContent,
            ),
        );
        body.append(...rows);
      };
    });
    resizeControls(form);
  }
  document.querySelectorAll(".table-wrapper").forEach(mount);
  document.addEventListener("gridready", (event) => {
    event.target.querySelectorAll(".table-wrapper").forEach(mount);
  });
})();
