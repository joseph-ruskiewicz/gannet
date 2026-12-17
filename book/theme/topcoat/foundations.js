(() => {
  const all = (selector, root = document) => [
    ...root.querySelectorAll(selector),
  ];
  for (const root of all(".tf-toast")) {
    const panel = root.querySelector("[role=status] > div");
    let trigger;
    let timer;
    function dismiss() {
      clearTimeout(timer);
      if (panel.contains(document.activeElement)) trigger.focus();
      panel.hidden = true;
    }
    function schedule() {
      clearTimeout(timer);
      if (
        !panel.hidden &&
        +root.dataset.duration &&
        !panel.matches(":hover, :focus-within")
      )
        timer = setTimeout(dismiss, +root.dataset.duration);
    }
    // Copy actions report success asynchronously and share one status region.
    root.addEventListener("toast", ({ detail }) => {
      trigger = detail.trigger;
      panel.querySelector("span").textContent = detail.message;
      panel.hidden = false;
      schedule();
    });
    document.addEventListener(
      "click",
      (event) => {
        if (
          !panel.hidden &&
          !panel.contains(event.target) &&
          !trigger.contains(event.target)
        )
          dismiss();
      },
      true,
    );
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !event.defaultPrevented && !panel.hidden)
        dismiss();
    });
    panel.querySelector("button").onclick = dismiss;
    panel.onmouseenter = panel.onfocusin = () => clearTimeout(timer);
    panel.onmouseleave = panel.onfocusout = () => queueMicrotask(schedule);
  }
  for (const root of all(".tf-menubar,.tf-context_menu")) {
    const triggers = all("[aria-haspopup=menu]", root);
    const bar = root.matches(".tf-menubar");
    for (const [i, trigger] of triggers.entries()) {
      const menu = trigger.nextElementSibling;
      const items = [...menu.children];
      const opened = () => menu.matches(":popover-open");
      function open(event, last = false) {
        if (!items.length) return;
        if (!opened()) menu.showPopover();
        const rect = trigger.getBoundingClientRect();
        const pointer = event?.type === "contextmenu" && event.button === 2;
        const x = pointer ? event.clientX : rect.left;
        let y = pointer ? event.clientY : rect.bottom;
        if (bar) {
          const below = rect.bottom + 10;
          const above = rect.top - 10 - menu.offsetHeight;
          y =
            below + menu.offsetHeight > innerHeight && above >= 0
              ? above
              : below;
        }
        menu.style.left =
          Math.max(0, Math.min(x, innerWidth - menu.offsetWidth)) + "px";
        menu.style.top =
          Math.max(0, Math.min(y, innerHeight - menu.offsetHeight)) + "px";
        items.at(last ? -1 : 0).focus();
      }
      menu.ontoggle = () =>
        trigger.setAttribute("aria-expanded", String(opened()));
      trigger.onclick = (e) => (opened() ? menu.hidePopover() : open(e));
      if (!bar)
        trigger.oncontextmenu = (e) => {
          e.preventDefault();
          open(e);
        };
      trigger.onfocus = () => {
        if (bar) triggers.forEach((t) => (t.tabIndex = t === trigger ? 0 : -1));
      };
      trigger.onkeydown = menu.onkeydown = (e) => {
        const k = e.key;
        const inside = menu.contains(e.target);
        if (k === "Escape" && opened()) {
          menu.hidePopover();
          trigger.focus();
        } else if (k === "Tab") {
          if (opened()) {
            menu.hidePopover();
            trigger.focus();
          }
          return;
        } else if (bar && ["ArrowLeft", "ArrowRight"].includes(k)) {
          const delta =
            (k === "ArrowRight" ? 1 : -1) *
            (getComputedStyle(root).direction === "rtl" ? -1 : 1);
          const next = triggers.at((i + delta) % triggers.length);
          next.focus();
          if (inside) next.click();
        } else if (k === "Home" || k === "End") {
          (inside ? items : triggers).at(k === "Home" ? 0 : -1)?.focus();
        } else if (k === "ArrowDown" || k === "ArrowUp") {
          if (inside)
            items
              .at(
                (items.indexOf(e.target) + (k === "ArrowDown" ? 1 : -1)) %
                  items.length,
              )
              .focus();
          else open(e, k === "ArrowUp");
        } else return;
        e.preventDefault();
      };
      for (const item of items)
        item.onclick = () => {
          menu.hidePopover();
          trigger.focus();
          root.dispatchEvent(
            new CustomEvent("menuaction", {
              bubbles: true,
              detail: { menu: trigger.textContent, action: item.textContent },
            }),
          );
        };
    }
  }
})();
