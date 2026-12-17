(() => {
  const palettes = [...document.querySelectorAll(".tcp")];
  let active = palettes[0];
  palettes.forEach((root, i) => {
    const $ = (s) => root.querySelector(s),
      launch = $(".tcp-launch"),
      input = $("input"),
      panel = $(".tcp-panel"),
      list = $(".tcp-results"),
      status = $("[role=status]");
    const items = [...list.children];
    list.id = "tcp-list-" + i;
    input.setAttribute("aria-controls", list.id);
    items.forEach((el, j) => (el.id = list.id + "-" + j));
    let matches = [],
      index = 0;
    function score(el, terms) {
      const title = el.querySelector("strong").textContent.toLowerCase();
      const text = (
        title +
        " " +
        el.querySelector("span").textContent +
        " " +
        el.dataset.words
      ).toLowerCase();
      let total = 0;
      for (const word of terms) {
        if (title === word) continue;
        if (title.startsWith(word)) total++;
        else if (title.includes(word)) total += 2;
        else if (text.includes(word)) total += 3;
        else {
          let pos = -1;
          for (const ch of word) {
            pos = text.indexOf(ch, pos + 1);
            if (pos === -1) return Infinity;
          }
          total += 4;
        }
      }
      return total;
    }
    function highlight(next, scroll = true) {
      if (!matches.length) {
        input.removeAttribute("aria-activedescendant");
        return;
      }
      matches[index]?.setAttribute("aria-selected", "false");
      index = (next + matches.length) % matches.length;
      const el = matches[index];
      el.setAttribute("aria-selected", "true");
      input.setAttribute("aria-activedescendant", el.id);
      if (scroll) {
        if (el.offsetTop < list.scrollTop) list.scrollTop = el.offsetTop;
        if (el.offsetTop + el.offsetHeight > list.scrollTop + list.clientHeight)
          list.scrollTop = el.offsetTop + el.offsetHeight - list.clientHeight;
      }
    }
    function search() {
      const terms = input.value
        .trim()
        .toLowerCase()
        .split(/\s+/)
        .filter(Boolean);
      matches = items
        .map((el) => [score(el, terms), el])
        .filter(([s]) => Number.isFinite(s))
        .sort((a, b) => a[0] - b[0])
        .map(([, el]) => el);
      items.forEach((el) => el.setAttribute("aria-selected", "false"));
      list.replaceChildren(...matches);
      $(".tf-empty").hidden = matches.length > 0;
      list.scrollTop = 0;
      status.textContent = matches.length
        ? matches.length + (matches.length === 1 ? " match" : " matches")
        : "No matches";
      highlight(0, false);
    }
    function show(open) {
      panel.hidden = !open;
      launch.setAttribute("aria-expanded", String(open));
      if (open) {
        input.value = "";
        search();
        input.focus();
      } else launch.focus();
    }
    function choose(el) {
      if (!el) return;
      const detail = {
        id: el.dataset.id,
        label: el.querySelector("strong").textContent,
      };
      input.value = "";
      search();
      root.dispatchEvent(
        new CustomEvent("commandselect", { bubbles: true, detail }),
      );
    }
    root.addEventListener("focusin", () => (active = root));
    launch.onclick = () => show(panel.hidden);
    $("[data-close]").onclick = () => show(false);
    input.oninput = search;
    input.onkeydown = (e) => {
      if (e.isComposing) return;
      switch (e.key) {
        case "ArrowDown":
          highlight(index + 1);
          break;
        case "ArrowUp":
          highlight(index - 1);
          break;
        case "Enter":
          choose(matches[index]);
          break;
        case "Home":
          highlight(0);
          break;
        case "End":
          highlight(matches.length - 1);
          break;
        default:
          return;
      }
      e.preventDefault();
    };
    root.onkeydown = (e) => {
      if (e.key === "Escape" && !panel.hidden) {
        e.preventDefault();
        show(false);
      }
    };
    list.onclick = (e) => choose(e.target.closest("[role=option]"));
    document.addEventListener("keydown", (e) => {
      if (active !== root || e.defaultPrevented || e.isComposing || e.repeat)
        return;
      if (
        (e.ctrlKey || e.metaKey) &&
        !e.altKey &&
        e.key.toLowerCase() === "k"
      ) {
        e.preventDefault();
        show(panel.hidden || document.activeElement !== input);
      }
      if (e.altKey && e.shiftKey && !e.ctrlKey && !e.metaKey) {
        const letter = e.code.startsWith("Key")
          ? e.code.slice(3).toLowerCase()
          : e.key.toLowerCase();
        const cmd = items.find(
          (el) => el.dataset.key && el.dataset.key === letter,
        );
        if (cmd) {
          e.preventDefault();
          choose(cmd);
        }
      }
    });
    search();
  });
})();
