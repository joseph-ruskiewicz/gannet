// Static equivalent of Prompt's copy_button. Read the current code after a recipe change.
(() => {
  const timers = new WeakMap();
  document.addEventListener("click", async (event) => {
    const button = event.target.closest('[data-slot="copy-button"]');
    if (!button) return;
    const code = button
      .closest('[data-slot="code-block"]')
      .querySelector("code");
    let message;
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.dataset.copied = "";
      button.setAttribute("aria-label", "Copied");
      button.title = "Copied";
      clearTimeout(timers.get(button));
      timers.set(
        button,
        setTimeout(() => {
          delete button.dataset.copied;
          button.setAttribute("aria-label", "Copy code");
          button.title = "Copy code";
        }, 2000),
      );
      message = "Code copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      message = "Code selected. Use your device’s Copy command.";
    }
    document.querySelector(".tf-toast").dispatchEvent(
      new CustomEvent("toast", {
        detail: { message, trigger: button },
      }),
    );
  });
})();
