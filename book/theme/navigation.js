(() => {
  const root = document.documentElement;
  const small = matchMedia("(max-width: 850px)");
  const sidebar = document.querySelector("#chapters");
  const chapterKey = "gannet-topcoat-chapter";
  const entry = location.pathname.split("/").pop();
  // Only the bare guide entry resumes. Chapter links and bookmarks are explicit.
  if (
    (!entry || entry === "index.html") &&
    !location.search &&
    !location.hash
  ) {
    try {
      const saved = localStorage.getItem(chapterKey);
      const link = [...sidebar.querySelectorAll("a")].find(
        (a) => a.getAttribute("href") === saved + ".html",
      );
      if (link && saved !== root.dataset.chapter) {
        location.replace(link.href);
        root.dataset.resuming = "";
        return;
      }
    } catch {}
  }
  function rememberChapter() {
    try {
      localStorage.setItem(chapterKey, root.dataset.chapter);
    } catch {}
  }
  // pageshow also runs when Back or Forward restores a cached chapter.
  window.addEventListener("pageshow", rememberChapter);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) rememberChapter();
  });

  const toggle = document.querySelector("#toggle");
  // Topcoat side_drawer shares one set of chapter links with the desktop sidebar.
  const panel = document.querySelector(".tb-drawer .panel");
  const cancel = panel.querySelector(".cancel");
  const content = document.querySelector(".content");
  function revealChapter() {
    const active = sidebar.querySelector("[aria-current]");
    sidebar.scrollTop = active.offsetTop - sidebar.clientHeight / 3;
  }
  function layout() {
    if (panel.open) panel.close();
    if (small.matches) {
      panel.append(sidebar);
      toggle.setAttribute("aria-haspopup", "dialog");
    } else {
      content.before(sidebar);
      toggle.removeAttribute("aria-haspopup");
    }
    sidebar.classList.remove("compact");
    toggle.setAttribute("aria-controls", small.matches ? panel.id : sidebar.id);
    toggle.setAttribute("aria-expanded", String(!small.matches));
    if (!small.matches) revealChapter();
  }
  layout();
  small.onchange = layout;
  toggle.onclick = () => {
    if (small.matches) {
      panel.showModal();
      cancel.focus();
    } else sidebar.classList.toggle("compact");
    const open = !sidebar.classList.contains("compact");
    toggle.setAttribute("aria-expanded", String(open));
    if (open) revealChapter();
  };
  cancel.onclick = () => panel.close();
  panel.onclick = (event) => {
    if (
      event.target === panel &&
      event.clientX > panel.getBoundingClientRect().right
    )
      panel.close();
  };
  panel.onclose = () => {
    if (!small.matches) return;
    toggle.setAttribute("aria-expanded", "false");
    toggle.focus();
    panel.dispatchEvent(
      new CustomEvent("drawerchange", { bubbles: true, detail: "Dismissed" }),
    );
  };
  const outline = [...document.querySelectorAll(".reading nav a[href^='#']")];
  const headings = outline.map((a) =>
    document.getElementById(decodeURIComponent(a.hash.slice(1))),
  );
  function updateOutline() {
    let active = -1;
    headings.forEach((heading, i) => {
      if (heading.getBoundingClientRect().top <= 110) active = i;
    });
    outline.forEach((a, i) => {
      if (i === active) a.setAttribute("aria-current", "location");
      else a.removeAttribute("aria-current");
    });
  }
  window.addEventListener("scroll", updateOutline, { passive: true });
  updateOutline();

  const system = matchMedia("(prefers-color-scheme: dark)");
  let theme = "system";
  try {
    theme = localStorage.getItem("gannet-theme") || theme;
  } catch {}
  function applyTheme() {
    const dark = theme === "dark" || (theme === "system" && system.matches);
    root.className = dark ? "dark" : "light";
    for (const button of document.querySelectorAll("[data-action]"))
      button.setAttribute(
        "aria-checked",
        String(theme === button.dataset.action),
      );
  }
  system.onchange = applyTheme;
  document.addEventListener("menuaction", ({ detail }) => {
    if (detail.menu === "Guide") {
      const links = [...document.querySelectorAll(".resources a")];
      links.find((link) => link.textContent === detail.action)?.click();
      return;
    }
    theme = detail.action.toLowerCase();
    try {
      localStorage.setItem("gannet-theme", theme);
    } catch {}
    applyTheme();
  });
  applyTheme();

  // Populate Topcoat's command palette before its deferred script mounts.
  const search = document.querySelector(".tcp");
  const results = search.querySelector(".tcp-results");
  for (const [id, chapter, title, words] of guideIndex) {
    const item = document.createElement("div");
    item.setAttribute("role", "option");
    item.dataset.id = id;
    item.dataset.words = words;
    const group = document.createElement("span");
    group.textContent = chapter;
    const label = document.createElement("strong");
    label.textContent = title;
    item.append(group, label);
    results.append(item);
  }
  const close = () => search.querySelector("[data-close]").click();
  search.addEventListener("commandselect", (event) => {
    close();
    location.href = event.detail.id;
  });
  document.addEventListener("click", (event) => {
    if (
      !search.contains(event.target) &&
      !search.querySelector(".tcp-panel").hidden
    )
      close();
  });
  document.addEventListener("keydown", (e) => {
    if (
      panel.open ||
      e.defaultPrevented ||
      e.altKey ||
      e.ctrlKey ||
      e.metaKey ||
      e.target.closest(
        "input,select,button,summary,[role=slider],[role=separator],[role=tabpanel],.tf-scroll_area",
      )
    )
      return;
    if (e.key === "/") {
      e.preventDefault();
      search.querySelector(".tcp-launch").click();
    }
    if (e.key === "ArrowLeft") document.querySelector('a[rel="prev"]')?.click();
    if (e.key === "ArrowRight")
      document.querySelector('a[rel="next"]')?.click();
  });
})();
