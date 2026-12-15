// VẠN PHÚC shared UI helpers: theme switch, toasts, confirm dialog.
// Text is always inserted with textContent; only constant icon markup is parsed.
"use strict";

const VP = (() => {
  const reduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ------------------------------------------------------------ theme
  // Lucian UX/UI Prompt #219 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#219 (adapted:
  // the new theme spreads as a circle from the switch)
  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("vp-theme", theme); } catch (e) { /* private mode */ }
    for (const button of document.querySelectorAll(".theme-toggle")) {
      button.setAttribute("aria-pressed", String(theme === "dark"));
      button.setAttribute("aria-label", theme === "dark" ? "Chuyển sang giao diện sáng" : "Chuyển sang giao diện tối");
    }
    document.dispatchEvent(new CustomEvent("vp-theme", { detail: theme }));
  }

  function toggleTheme(event) {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    if (!document.startViewTransition || reduced()) { applyTheme(next); return; }
    const rect = event.currentTarget.getBoundingClientRect();
    const x = rect.left + rect.width / 2, y = rect.top + rect.height / 2;
    const radius = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    const transition = document.startViewTransition(() => applyTheme(next));
    transition.ready.then(() => {
      document.documentElement.animate(
        { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${radius}px at ${x}px ${y}px)`] },
        { duration: 650, easing: "cubic-bezier(.2,.7,.2,1)", pseudoElement: "::view-transition-new(root)" });
    }).catch(() => {});
  }

  function themeToggle() {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "theme-toggle";
    for (let i = 0; i < 3; i++) { const star = document.createElement("span"); star.className = "star"; button.append(star); }
    const knob = document.createElement("span"); knob.className = "knob"; button.append(knob);
    button.addEventListener("click", toggleTheme);
    return button;
  }

  function mountThemeToggles() {
    for (const slot of document.querySelectorAll("[data-theme-slot]")) slot.append(themeToggle());
    applyTheme(document.documentElement.dataset.theme || "light");
  }

  // ------------------------------------------------------------ toasts
  // Lucian UX/UI Prompt #435 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#435 (adapted)
  const TICK = '<path d="M5 12.5l4.5 4.5L19 7.5" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>';
  const BANG = '<path d="M12 7v6" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"/><circle cx="12" cy="17" r="1.4" fill="currentColor"/>';
  function toast(text, { kind = "ok", face = null, ms = 3200 } = {}) {
    let box = document.querySelector(".toasts");
    if (!box) {
      box = document.createElement("div"); box.className = "toasts";
      box.setAttribute("role", "status"); box.setAttribute("aria-live", "polite");
      document.body.append(box);
    }
    const node = document.createElement("div");
    node.className = "toast" + (kind === "error" ? " error" : "");
    if (face) {
      const img = document.createElement("img"); img.className = "face"; img.src = face; img.alt = "";
      node.append(img);
    } else {
      const ic = document.createElement("span"); ic.className = "ti";
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("viewBox", "0 0 24 24"); svg.setAttribute("width", "16"); svg.setAttribute("height", "16");
      svg.innerHTML = kind === "error" ? BANG : TICK; // constant markup only
      ic.append(svg); node.append(ic);
    }
    const span = document.createElement("span"); span.textContent = text; node.append(span);
    box.append(node);
    while (box.children.length > 3) box.firstElementChild.remove();
    setTimeout(() => { node.classList.add("out"); setTimeout(() => node.remove(), 320); }, ms);
  }

  // ------------------------------------------------------------ confirm dialog
  // Lucian UX/UI Prompt #436 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#436 (adapted)
  const TRASH = '<path d="M5 7h14M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>';
  function confirmDialog({ title, text, ok = "Xóa", cancel = "Hủy" }) {
    return new Promise(resolve => {
      const dialog = document.createElement("dialog");
      dialog.className = "modal";
      const body = document.createElement("div"); body.className = "modal-body";
      const mi = document.createElement("div"); mi.className = "mi";
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("viewBox", "0 0 24 24"); svg.setAttribute("width", "26"); svg.setAttribute("height", "26");
      svg.innerHTML = TRASH; // constant markup only
      mi.append(svg);
      const h = document.createElement("h3"); h.textContent = title;
      const p = document.createElement("p"); p.textContent = text;
      body.append(mi, h, p);
      const actions = document.createElement("div"); actions.className = "modal-actions";
      const no = document.createElement("button"); no.type = "button"; no.textContent = cancel;
      const yes = document.createElement("button"); yes.type = "button"; yes.className = "danger-btn"; yes.textContent = ok;
      actions.append(no, yes);
      dialog.append(body, actions);
      document.body.append(dialog);
      const done = value => { dialog.close(); dialog.remove(); resolve(value); };
      no.addEventListener("click", () => done(false));
      yes.addEventListener("click", () => done(true));
      dialog.addEventListener("cancel", event => { event.preventDefault(); done(false); });
      dialog.showModal();
      no.focus();
    });
  }

  // ------------------------------------------------------------ form helpers
  // Lucian UX/UI Prompt #244 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#244 (adapted)
  function shake(node) {
    if (!node) return;
    node.classList.remove("shake"); void node.offsetWidth; node.classList.add("shake");
    setTimeout(() => node.classList.remove("shake"), 500);
  }
  function markField(input, message) {
    const field = input.closest(".field");
    if (!field) return;
    field.classList.toggle("is-invalid", Boolean(message));
    let line = field.querySelector(".msg-line");
    if (message) {
      if (!line) { line = document.createElement("span"); line.className = "msg-line"; field.append(line); }
      line.textContent = message;
    } else if (line) {
      line.remove();
    }
  }
  function jumpTo(input) {
    input.scrollIntoView({ block: "center", behavior: reduced() ? "auto" : "smooth" });
    setTimeout(() => { input.focus({ preventScroll: true }); shake(input.closest(".field") || input); }, reduced() ? 0 : 280);
  }

  document.addEventListener("DOMContentLoaded", mountThemeToggles);
  return { toast, confirmDialog, shake, markField, jumpTo, reduced, applyTheme };
})();
