document.querySelectorAll(".tb-tabs").forEach((root) => {
  const $ = (s) => root.querySelector(s),
    el = (parent, tag, text = "") => {
      const n = document.createElement(tag);
      n.textContent = text;
      parent.append(n);
      return n;
    },
    fmt = (n) => n.toLocaleString("en-US", { maximumFractionDigits: 2 });

  const list = [...root.querySelectorAll('[role="tab"]')],
    panels = root.querySelectorAll("article"),
    prefix = "tabs-" + Math.random().toString(36).slice(2);
  function select(i) {
    list.forEach((b, j) => {
      b.tabIndex = i === j ? 0 : -1;
      b.setAttribute("aria-selected", i === j);
      panels[j].hidden = j !== i;
    });
    root.dispatchEvent(
      new CustomEvent("tabchange", { bubbles: true, detail: i }),
    );
  }
  list.forEach((b, i) => {
    b.id = prefix + i;
    panels[i].id = b.id + "-panel";
    panels[i].setAttribute("aria-labelledby", b.id);
    b.setAttribute("aria-controls", panels[i].id);
    b.onclick = () => select(i);
    b.onkeydown = (e) => {
      const n = list.length,
        j = {
          ArrowRight: (i + 1) % n,
          ArrowLeft: (i + n - 1) % n,
          Home: 0,
          End: n - 1,
        }[e.key];
      if (Number.isInteger(j)) {
        e.preventDefault();
        list[j].focus();
        select(j);
      }
    };
  });
  if (list.length)
    select(
      Math.max(
        0,
        list.findIndex((b) => b.ariaSelected === "true"),
      ),
    );
});
