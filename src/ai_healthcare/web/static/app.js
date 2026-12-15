// VẠN PHÚC web UI. All text from the server is inserted with textContent
// (never innerHTML), so user and model text cannot inject markup. Only the
// constant icon markup below is parsed as SVG.
"use strict";

const ASSISTANT = "VẠN PHÚC";

const ICONS = {
  health: '<path d="M6 3v5a4 4 0 0 0 8 0V3M6 3H5m1 0h1m7 0h-1m1 0h1M10 12v3a5 5 0 0 0 10 0v-2" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><circle cx="20" cy="11" r="2" fill="none" stroke="currentColor" stroke-width="1.8"/>',
  symptom: '<path d="M14 14.8V5a2 2 0 1 0-4 0v9.8a4 4 0 1 0 4 0Z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M12 9v7" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><circle cx="12" cy="17.5" r="1.6" fill="currentColor"/>',
  medication: '<rect x="3.2" y="8.6" width="17.6" height="6.8" rx="3.4" transform="rotate(-45 12 12)" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M9.6 9.6l4.8 4.8" stroke="currentColor" stroke-width="1.8"/>',
  talk: '<path d="M20 12a7 7 0 0 1-10.4 6.1L4 19.5l1.4-4.6A7 7 0 1 1 20 12Z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M12 15.2s-3-1.7-3-3.6a1.6 1.6 0 0 1 3-.8 1.6 1.6 0 0 1 3 .8c0 1.9-3 3.6-3 3.6Z" fill="currentColor"/>',
  trash: '<path d="M5 7h14M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
  alert: '<path d="M12 3 2 20h20L12 3Z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M12 10v4" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><circle cx="12" cy="17" r="1.1" fill="currentColor"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2.5" fill="none" stroke="currentColor" stroke-width="1.9"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2" fill="none" stroke="currentColor" stroke-width="1.9"/>',
  check: '<path d="M5 12.5l4.5 4.5L19 7.5" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>',
  retry: '<path d="M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>',
  plug: '<g class="l"><path d="M3 12h5M8 7v10h3a4 4 0 0 0 0-8" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></g><g class="r"><path d="M21 12h-4M17 8v8h-2a3 3 0 0 1 0-6h2M13 10.5h-1.5M13 13.5h-1.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></g>',
  book: '<path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2V5Z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M8 7h7" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>',
};

function icon(name, size = 18) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", size); svg.setAttribute("height", size);
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = ICONS[name]; // constant markup only
  return svg;
}

const TABS = [
  { id: "health", label: "Hỏi đáp sức khỏe", desc: "Kiến thức về bệnh, phòng ngừa, xét nghiệm – có trích nguồn.",
    placeholder: "Hỏi về một bệnh, cách phòng ngừa, xét nghiệm…",
    figure: "/static/character/hero.webp",
    examples: ["Bệnh tăng huyết áp có nguy hiểm không?", "Thiếu máu do thiếu sắt có biểu hiện gì?", "Hen phế quản khác COPD như thế nào?"] },
  { id: "symptom", label: "Triệu chứng", desc: "Mô tả triệu chứng, nhận gợi ý mức độ và thông tin tham khảo.",
    placeholder: "Mô tả triệu chứng: ở đâu, từ khi nào, mức độ…",
    figure: "/static/character/guide.webp",
    examples: ["Tôi bị đau đầu âm ỉ từ sáng, hơi buồn nôn", "Con tôi sốt 38,5 độ từ tối qua", "Tôi ho khan kéo dài hai tuần nay"] },
  { id: "medication", label: "Thuốc", desc: "Công dụng, liều, tác dụng phụ, tương tác – theo nhãn thuốc FDA.",
    placeholder: "Hỏi về một thuốc: công dụng, liều, tác dụng phụ, tương tác…",
    figure: "/static/character/success.webp",
    examples: ["Paracetamol uống tối đa bao nhiêu một ngày?", "Uống ibuprofen cùng aspirin được không?", "Metformin có tác dụng phụ gì?"] },
  { id: "talk", label: "Tâm sự", desc: "Một người bạn lắng nghe khi bạn căng thẳng, buồn hay cô đơn.",
    placeholder: "Chia sẻ điều bạn đang cảm thấy…",
    figure: "/static/character/care.webp",
    examples: ["Dạo này mình áp lực công việc quá", "Mình thấy cô đơn khi sống xa nhà", "Làm sao để bớt lo âu trước kỳ thi?"] },
];
const TAB_BY_ID = Object.fromEntries(TABS.map(t => [t.id, t]));
const BLOCK_TITLES = { medical: ["Hỏi đáp sức khỏe", "health"], medication: ["Thuốc", "medication"], psychology: ["Tâm sự", "talk"] };

const $ = id => document.getElementById(id);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
};

let currentTab = "health";
let currentId = null;
let busy = false;

// ---------------------------------------------------------------- api
async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  if (response.status === 401) { window.location.href = "/login"; throw new Error("unauthorized"); }
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

// ---------------------------------------------------------------- tabs
// Lucian UX/UI Prompt #039 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#039 (adapted)
function placePill() {
  const pill = document.querySelector("#tabs .tab-pill");
  const on = document.querySelector('#tabs .tab[aria-selected="true"]');
  if (!pill || !on) return;
  pill.style.width = on.offsetWidth + "px";
  pill.style.height = on.offsetHeight + "px";
  pill.style.transform = `translate(${on.offsetLeft}px, ${on.offsetTop}px)`;
}

function showFigure() {
  const img = $("heroImg");
  const next = TAB_BY_ID[currentTab].figure;
  if (!img || img.getAttribute("src") === next) return;
  if (VP.reduced()) { img.src = next; return; }
  img.classList.add("out");
  setTimeout(() => {
    img.src = next;
    img.onload = () => img.classList.remove("out");
  }, 220);
}

// Rotating example in the empty input.
// Lucian UX/UI Prompt #233 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#233 (adapted)
let hintTimer = null;
function rotateHints() {
  clearTimeout(hintTimer);
  const input = $("input");
  const tab = TAB_BY_ID[currentTab];
  input.placeholder = tab.placeholder;
  if (VP.reduced()) return;
  const lines = [tab.placeholder, ...tab.examples.map(e => `Ví dụ: ${e}`)];
  let n = 0, pos = 0;
  const tick = () => {
    if (document.activeElement === input || input.value) { input.placeholder = tab.placeholder; hintTimer = setTimeout(tick, 1200); return; }
    const line = lines[n];
    if (pos < line.length) {
      pos += 1; input.placeholder = line.slice(0, pos);
      hintTimer = setTimeout(tick, 28);
    } else {
      hintTimer = setTimeout(() => { n = (n + 1) % lines.length; pos = 0; tick(); }, 2600);
    }
  };
  hintTimer = setTimeout(tick, 2600);
}

function renderTabs() {
  const tabs = $("tabs");
  tabs.replaceChildren(el("span", "tab-pill"));
  for (const tab of TABS) {
    const button = el("button", "tab");
    button.type = "button";
    button.setAttribute("role", "tab");
    button.setAttribute("aria-selected", String(tab.id === currentTab));
    button.append(icon(tab.id, 16), el("span", null, tab.label));
    button.addEventListener("click", () => selectTab(tab.id));
    tabs.append(button);
  }
  requestAnimationFrame(placePill);
  showFigure();
  rotateHints();

  const examples = $("examples");
  examples.replaceChildren();
  for (const text of TAB_BY_ID[currentTab].examples) {
    const chip = el("button", "example", text);
    chip.type = "button";
    chip.addEventListener("click", () => { $("input").value = text; send(); });
    examples.append(chip);
  }

  const features = $("features");
  features.replaceChildren();
  for (const tab of TABS) {
    const card = el("button", "feature" + (tab.id === currentTab ? " active" : ""));
    card.type = "button";
    const ico = el("div", "ico"); ico.append(icon(tab.id, 20));
    card.append(ico, el("div", "ft", tab.label), el("div", "fd", tab.desc));
    card.addEventListener("click", () => selectTab(tab.id));
    // Lucian UX/UI Prompt #228 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#228 (adapted)
    card.addEventListener("pointermove", event => {
      const r = card.getBoundingClientRect();
      card.style.setProperty("--mx", `${event.clientX - r.left}px`);
      card.style.setProperty("--my", `${event.clientY - r.top}px`);
    });
    features.append(card);
  }
}

function selectTab(id) {
  currentTab = id;
  renderTabs();
  $("input").focus();
}

// ---------------------------------------------------------------- rendering
function setMode(chat) {
  document.body.classList.toggle("chat-mode", chat);
  document.body.classList.toggle("welcome-mode", !chat);
}

function paragraphs(container, text) {
  for (const part of String(text).split(/\n{2,}/)) {
    if (part.trim()) container.append(el("p", null, part.trim()));
  }
}

function title(text, iconName) {
  const node = el("div", "block-title");
  if (iconName) node.append(icon(iconName, 15));
  node.append(el("span", null, text));
  return node;
}

// ------------------------------------------------- reference side panel
function openRefs(sources, label, highlight) {
  const list = $("refsList");
  list.replaceChildren();
  $("refsTitle").textContent = `${label} (${sources.length})`;
  let target = null;
  for (const s of sources) {
    const card = el("div", "ref-card" + (s.n === highlight ? " active" : ""));
    const head = el("div", "ref-head");
    head.append(el("span", "ref-n", String(s.n)), el("span", "ref-title", s.title));
    card.append(head, el("div", "ref-src", s.source));
    if (s.excerpt) card.append(el("blockquote", null, s.excerpt));
    if (s.url && /^https?:\/\//.test(s.url)) {
      const link = el("a", "ref-link", "Mở nguồn gốc ↗");
      link.href = s.url; link.target = "_blank"; link.rel = "noopener noreferrer";
      card.append(link);
    }
    if (s.n === highlight) target = card;
    list.append(card);
  }
  document.body.classList.add("refs-open");
  if (target) target.scrollIntoView({ block: "nearest" });
}

function researchBar(block, label) {
  const bar = el("button", "research-bar");
  bar.type = "button";
  const count = block.retrieved || block.sources.length;
  bar.append(icon("book", 15), el("span", null,
    `Đã tra cứu ${count} đoạn tài liệu · trích dẫn ${block.sources.length} nguồn`), el("span", "chev", "›"));
  bar.addEventListener("click", () => openRefs(block.sources, label));
  return bar;
}

function claimsList(claims, sources = [], label = "") {
  // Claims with a `section` (structured answers) are grouped under headings.
  const box = el("div", "claims");
  let list = null, current;
  for (const claim of claims) {
    const section = claim.section || null;
    if (!list || section !== current) {
      if (section) box.append(el("h4", "claim-section", section));
      list = el("ul"); box.append(list); current = section;
    }
    const item = el("li", null, claim.text);
    for (const n of claim.refs) {
      const ref = el("button", "ref", String(n));
      ref.type = "button"; ref.title = "Xem nguồn";
      ref.addEventListener("click", () => {
        for (const old of document.querySelectorAll("li.cited")) old.classList.remove("cited");
        item.classList.add("cited");
        openRefs(sources, label, n);
      });
      item.append(ref);
    }
    list.append(item);
  }
  return box;
}

function playbookView(pb) {
  // v3 psychology guide: vetted sections with source references (textContent only).
  const label = "Nguồn của cẩm nang";
  const sources = (pb.sources || []).map(s => {
    let host = "";
    try { host = new URL(s.url).hostname; } catch (e) { host = ""; }
    return { n: s.n, title: s.title, source: host, excerpt: s.quote, url: s.url };
  });
  const body = el("div", "playbook");
  if (sources.length) body.append(researchBar({ retrieved: sources.length, sources }, label));
  for (const sec of pb.sections || []) {
    body.append(el("h4", "claim-section", sec.heading));
    let list = null, last = null;
    for (const raw of String(sec.text).split(/\n+/)) {
      const line = raw.trim();
      if (!line) continue;
      if (/^[-•*]\s+/.test(line)) {
        if (!list) { list = el("ul"); body.append(list); }
        last = el("li", null, line.replace(/^[-•*]\s+/, ""));
        list.append(last);
      } else {
        list = null;
        last = el("p", null, line);
        body.append(last);
      }
    }
    if (last) for (const n of sec.refs || []) {
      const ref = el("button", "ref", String(n));
      ref.type = "button"; ref.title = "Xem nguồn";
      ref.addEventListener("click", () => openRefs(sources, label, n));
      last.append(ref);
    }
  }
  if (pb.expanded) {
    const wrap = el("div", "playbook-open");
    wrap.append(el("div", "playbook-title", pb.title), body);
    return wrap;
  }
  const details = el("details", "playbook-collapsed");
  details.append(el("summary", null, `Gợi ý cụ thể: ${pb.title}`), body);
  return details;
}

function renderBlock(block) {
  const box = el("div", "block");
  switch (block.type) {
    case "alert":
      box.classList.add(block.level === "emergency" ? "alert-emergency" : "alert-urgent");
      box.append(title(block.level === "emergency" ? "Cấp cứu – gọi 115 ngay" : "Nên đi khám trong hôm nay", "alert"));
      paragraphs(box, block.text);
      break;
    case "psychology":
      box.classList.add(`level-${block.level}`);
      box.append(title(...BLOCK_TITLES.psychology));
      paragraphs(box, block.text);
      if (block.playbook) box.append(playbookView(block.playbook));
      if (block.info) {  // source-checked reference block (2026-12-11)
        const label = "Tài liệu tham khảo";
        const info = el("div", "psy-info");
        info.append(el("div", "playbook-title", "Thông tin tham khảo"));
        if (block.info.sources.length) info.append(researchBar(block.info, label));
        info.append(claimsList(block.info.claims, block.info.sources, label));
        info.append(el("div", "notice", block.info.notice));
        box.append(info);
      }
      break;
    case "medication":
    case "medical": {
      box.append(title(...BLOCK_TITLES[block.type]));
      if (block.claims.length) {
        const label = block.type === "medical" ? "Tài liệu tham khảo" : "Nguồn dữ liệu thuốc";
        if (block.text) paragraphs(box, block.text);  // medication opening (fixed text)
        if (block.sources.length) box.append(researchBar(block, label));
        box.append(claimsList(block.claims, block.sources, label));
      } else if (block.text) {
        box.classList.add("level-info");
        paragraphs(box, block.text);
      }
      for (const notice of block.notices || []) box.append(el("div", "notice", notice));
      break;
    }
    case "profile": {
      box.classList.add("profile");
      box.append(title("Lưu ý theo hồ sơ của bạn", "alert"));
      for (const item of block.items) {
        const row = el("div", `pw ${item.level || ""}`, item.text);
        box.append(row);
        if (item.source) box.append(el("div", "pw-src", `Nguồn: ${item.source}`));
      }
      break;
    }
    case "otc": {
      box.classList.add("otc");
      box.append(title(block.status === "none" ? "Thuốc" : "Thuốc không kê đơn có thể tham khảo", "medication"));
      if (block.lead) box.append(el("p", null, block.lead));
      if ((block.lead_points || []).length) {
        const list = el("ul");
        for (const t of block.lead_points) list.append(el("li", null, t));
        box.append(list);
      }
      if (block.intro) box.append(block.status === "none" ? el("p", null, block.intro) : el("div", "notice", block.intro));
      for (const g of block.groups || []) {
        box.append(el("h4", "claim-section", g.title));
        if (g.self_care_only) box.append(el("p", null, "Chưa có hoạt chất không kê đơn đủ căn cứ để gợi ý; hãy ưu tiên tự chăm sóc."));
        const items = [...(g.items || []), ...(g.withheld || [])];
        if (items.length) {
          const list = el("ul");
          for (const t of items) list.append(el("li", null, t));
          box.append(list);
        }
        if ((g.see_doctor || []).length) {
          box.append(el("div", "otc-doctor", "Nên đi khám nếu:"));
          const list = el("ul");
          for (const t of g.see_doctor) list.append(el("li", null, t));
          box.append(list);
        }
      }
      box.append(el("div", "notice otc-notice", block.notice));
      if (block.source) box.append(el("div", "pw-src", `Nguồn: ${block.source}`));
      break;
    }
    case "questions": {
      box.classList.add("questions");
      if (block.intro) box.append(title(block.intro));
      const list = el("ul");
      for (const q of block.items) list.append(el("li", null, q));
      box.append(list);
      break;
    }
    default:
      if (block.level && block.level !== "normal") box.classList.add(`level-${block.level}`);
      paragraphs(box, block.text);
  }
  return box;
}

function avatar(thinking = false) {
  const wrap = el("span", "avatar-wrap" + (thinking ? " thinking" : ""));
  const img = el("img", "avatar"); img.src = "/static/character/avatar-96.webp"; img.alt = "";
  wrap.append(img);
  return wrap;
}

function appendUser(text) {
  const row = el("div", "msg user");
  row.append(el("div", "bubble", text));
  $("thread").append(row);
}

// Lucian UX/UI Prompt #008 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#008 (adapted)
function copyButton(body) {
  const button = el("button", "copy-btn");
  button.type = "button";
  const ic = el("span", "ic");
  const base = icon("copy", 14); base.classList.add("base");
  const done = icon("check", 14); done.classList.add("done");
  ic.append(base, done);
  const label = el("span", null, "Sao chép");
  button.append(ic, label);
  button.addEventListener("click", async () => {
    const text = [...body.querySelectorAll(".block")].map(b => b.innerText.trim()).filter(Boolean).join("\n\n");
    try {
      await navigator.clipboard.writeText(text);
      button.classList.add("copied"); label.textContent = "Đã chép";
      setTimeout(() => { button.classList.remove("copied"); label.textContent = "Sao chép"; }, 1800);
    } catch (error) {
      VP.toast("Không sao chép được trên trình duyệt này.", { kind: "error" });
    }
  });
  return button;
}

function appendAssistant(reply, animate = false) {
  const row = el("div", "msg assistant");
  const body = el("div", "assistant-body");
  body.append(el("div", "who", ASSISTANT));
  let delay = 0;
  for (const block of reply.blocks || []) {
    const node = renderBlock(block);
    // Emergency and urgent blocks are shown at once, never animated.
    if (animate && block.type !== "alert") {
      node.classList.add("reveal"); node.style.animationDelay = `${delay}ms`; delay += 90;
    }
    body.append(node);
  }
  const meta = reply.meta || {};
  const line = el("div", "meta");
  if (meta.agent_labels && meta.agent_labels.length) {
    meta.agents.forEach((agent, i) => {
      const chip = el("span", "chip-agent");
      const key = { medical_rag: "health", symptom: "symptom", medication: "medication", psychology_support: "talk" }[agent];
      if (key) chip.append(icon(key, 13));
      chip.append(el("span", null, meta.agent_labels[i]));
      line.append(chip);
    });
    if (meta.latency_ms) line.append(el("span", null, `${(meta.latency_ms / 1000).toFixed(1)} giây`));
  }
  if ((reply.blocks || []).length) line.append(copyButton(body));
  if (line.childElementCount) {
    if (animate) { line.classList.add("reveal"); line.style.animationDelay = `${delay}ms`; }
    body.append(line);
  }
  row.append(avatar(), body);
  $("thread").append(row);
}

// Steps of the running turn: each fixed progress label from the server is a step.
// Lucian UX/UI Prompt #454 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#454 (adapted)
function appendTyping() {
  const row = el("div", "msg assistant");
  const body = el("div", "assistant-body");
  const card = el("div", "steps");
  card.setAttribute("role", "status");
  const list = el("ol");
  const foot = el("div", "foot");
  const time = el("span", "time", "0 giây");
  foot.append(el("span", "pulse"), el("span", null, `${ASSISTANT} đang làm việc cho bạn`), time);
  card.append(list, foot);
  body.append(el("div", "who", ASSISTANT), card);
  row.append(avatar(true), body);
  $("thread").append(row);
  let current = null;
  const addStep = text => {
    if (current && current.dataset.label === text) return;
    if (current) { current.classList.remove("run"); current.classList.add("done"); }
    const li = el("li", "run");
    li.dataset.label = text;
    const ic = el("span", "ic");
    const ck = el("span", "ck"); ck.append(icon("check", 12));
    ic.append(el("span", "spin"), ck);
    li.append(ic, el("span", "tx", text));
    list.append(li);
    while (list.children.length > 5) list.firstElementChild.remove();
    current = li;
    scrollDown();
  };
  addStep("Đã nhận câu hỏi");
  const started = Date.now();
  const timer = setInterval(() => { time.textContent = `${Math.round((Date.now() - started) / 1000)} giây`; }, 1000);
  const stop = () => { clearInterval(timer); row.remove(); };
  // Progress labels are fixed step names from the server, never answer text.
  stop.setStep = addStep;
  return stop;
}

// Lucian UX/UI Prompt #090 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#090 (adapted)
function appendError(text) {
  const row = el("div", "msg assistant");
  const body = el("div", "assistant-body");
  const card = el("div", "error-card");
  card.setAttribute("role", "alert");
  const plug = icon("plug", 46); plug.classList.add("plug");
  const txt = el("div", "txt");
  txt.append(el("b", null, `Không kết nối được máy chủ ${ASSISTANT}`),
             el("small", null, "Hãy kiểm tra máy chủ, Ollama và Qdrant đang chạy, rồi thử lại."));
  const retry = el("button", "retry-btn");
  retry.type = "button";
  retry.append(icon("retry", 15), el("span", null, "Thử lại"));
  retry.addEventListener("click", () => { row.remove(); send(text); });
  card.append(plug, txt, retry);
  body.append(el("div", "who", ASSISTANT), card);
  row.append(avatar(), body);
  $("thread").append(row);
}

// The turn as NDJSON: progress lines, then one "done" line with the reply.
async function sendStreamed(path, payload, onProgress) {
  const response = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" },
                                       body: JSON.stringify({ ...payload, stream: true }) });
  if (response.status === 401) { window.location.href = "/login"; throw new Error("unauthorized"); }
  if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, cut).trim();
      buffer = buffer.slice(cut + 1);
      if (!line) continue;
      const event = JSON.parse(line);
      if (event.type === "progress") onProgress(event.label);
      else if (event.type === "done") return event;
      else throw new Error("turn failed");
    }
  }
  throw new Error("stream ended");
}

function scrollDown() { const t = $("thread"); t.scrollTop = t.scrollHeight; }

// ---------------------------------------------------------------- history
async function refreshHistory() {
  const { conversations } = await api("/api/conversations");
  const nav = $("history");
  nav.replaceChildren();
  if (!conversations.length) { nav.append(el("div", "history-empty", "Chưa có cuộc trò chuyện nào.")); return; }
  for (const c of conversations) {
    const item = el("button", "history-item" + (c.id === currentId ? " active" : ""));
    item.type = "button";
    const ico = el("span", "ico"); ico.append(icon(TAB_BY_ID[c.tab] ? c.tab : "health", 15));
    const del = el("span", "del"); del.title = "Xóa"; del.append(icon("trash", 15));
    del.addEventListener("click", async event => {
      event.stopPropagation();
      await api(`/api/conversations/${c.id}`, { method: "DELETE" });
      VP.toast("Đã xóa cuộc trò chuyện.");
      if (c.id === currentId) newChat(); else refreshHistory();
    });
    item.append(ico, el("span", "t", c.title), del);
    item.addEventListener("click", () => openConversation(c.id));
    nav.append(item);
  }
}

function closeSidebar() { $("sidebar").classList.remove("open"); }

async function openConversation(id) {
  const data = await api(`/api/conversations/${id}`);
  currentId = data.id; currentTab = data.tab;
  renderTabs();
  $("thread").replaceChildren();
  for (const m of data.messages) m.role === "user" ? appendUser(m.text) : appendAssistant(m);
  setMode(data.messages.length > 0);
  $("topTitle").textContent = data.title;
  closeSidebar();
  scrollDown();
  refreshHistory();
}

function newChat() {
  currentId = null;
  $("thread").replaceChildren();
  $("topTitle").textContent = ASSISTANT;
  setMode(false);
  renderTabs();
  refreshHistory();
  closeSidebar();
  $("input").focus();
}

// ---------------------------------------------------------------- send
// `retryText` resends a failed turn without repeating the user's bubble.
async function send(retryText) {
  const input = $("input");
  const retry = typeof retryText === "string";
  const text = retry ? retryText : input.value.trim();
  if (!text || busy) return;
  busy = true; $("send").disabled = true;
  if (!retry) {
    input.value = ""; autosize(); updateCounter();
    // Lucian UX/UI Prompt #005 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#005 (adapted)
    const button = $("send");
    button.classList.remove("fly"); void button.offsetWidth; button.classList.add("fly");
    setTimeout(() => button.classList.remove("fly"), 750);
  }
  setMode(true);
  if (!retry) appendUser(text);
  const stopTyping = appendTyping();
  scrollDown();
  try {
    if (!currentId) {
      const created = await api("/api/conversations", { method: "POST", body: JSON.stringify({ tab: currentTab }) });
      currentId = created.id;
    }
    const data = await sendStreamed(`/api/conversations/${currentId}/messages`, { message: text, tab: currentTab },
                                    label => stopTyping.setStep(label));
    stopTyping();
    appendAssistant(data.reply, true);
    $("topTitle").textContent = data.conversation.title;
    refreshHistory();
  } catch (error) {
    stopTyping();
    appendError(text);
  } finally {
    busy = false; $("send").disabled = false;
    scrollDown(); input.focus();
  }
}

function autosize() {
  const input = $("input");
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 200) + "px";
}

// ---------------------------------------------------------------- init
$("form").addEventListener("submit", event => { event.preventDefault(); send(); });
$("input").addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); send(); }
});
$("input").addEventListener("input", autosize);
$("newChat").addEventListener("click", newChat);
$("menu").addEventListener("click", () => $("sidebar").classList.toggle("open"));
$("scrim").addEventListener("click", closeSidebar);
$("refsClose").addEventListener("click", () => document.body.classList.remove("refs-open"));
$("logout").addEventListener("click", async () => {
  await fetch("/api/auth/logout", { method: "POST", headers: { "Content-Type": "application/json" } });
  window.location.href = "/login";
});
$("clearHistory").addEventListener("click", async () => {
  const ok = await VP.confirmDialog({ title: "Xóa toàn bộ lịch sử?",
    text: "Mọi cuộc trò chuyện của tài khoản này sẽ bị xóa và không thể hoàn tác.", ok: "Xóa hết" });
  if (!ok) return;
  await api("/api/conversations", { method: "DELETE" });
  VP.toast("Đã xóa toàn bộ lịch sử trò chuyện.");
  newChat();
});

// Lucian UX/UI Prompt #467 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#467 (adapted)
function updateCounter() {
  const input = $("input"), counter = $("counter");
  const n = input.value.length, max = Number(input.maxLength) || 8000;
  counter.textContent = `${n.toLocaleString("vi-VN")}/${max.toLocaleString("vi-VN")}`;
  counter.classList.toggle("show", n > max * 0.7);
  counter.classList.toggle("warn", n > max * 0.9 && n < max);
  counter.classList.toggle("full", n >= max);
}
$("input").addEventListener("input", updateCounter);
window.addEventListener("resize", placePill);

// Aurora of the welcome screen: five soft lights drifting, one following the cursor.
// Lucian UX/UI Prompt #319 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#319 (adapted)
(function aurora() {
  const canvas = $("aurora"), cx = canvas.getContext("2d"), S = canvas.width;
  const PAL = {
    light: { bg: [244, 248, 251], mode: "source-over", a: .55, c: ["#5eead4", "#7dd3fc", "#a5b4fc", "#6ee7b7", "#fde68a"] },
    dark: { bg: [7, 16, 27], mode: "lighter", a: .7, c: ["#0d9488", "#0e7490", "#4338ca", "#047857", "#b45309"] },
  };
  const rgb = h => { const n = parseInt(h.slice(1), 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; };
  const B = [0, 1, 2, 3, 4].map(i => ({ bx: .2 + (i * .37) % .7, by: .25 + (i * .53) % .6, r: .42 + (i % 3) * .1, ph: i * 1.7, sp: .12 + i * .025 }));
  let ptr = null, follow = { x: .5, y: .5 }, t = 0, last = 0, raf = 0;
  const pal = () => PAL[document.documentElement.dataset.theme === "dark" ? "dark" : "light"];
  function draw() {
    const p = pal();
    cx.globalCompositeOperation = "source-over";
    cx.fillStyle = `rgb(${p.bg.join(",")})`; cx.fillRect(0, 0, S, S);
    cx.globalCompositeOperation = p.mode;
    B.forEach((b, i) => {
      let x = b.bx + Math.sin(t * b.sp + b.ph) * .18, y = b.by + Math.cos(t * b.sp * .8 + b.ph * 1.3) * .16;
      if (ptr) { x += (ptr.x - x) * .15; y += (ptr.y - y) * .15; }
      if (i === 0) { x = follow.x; y = follow.y; }
      const c = rgb(p.c[i]).join(",");
      const g = cx.createRadialGradient(x * S, y * S, 0, x * S, y * S, b.r * S);
      g.addColorStop(0, `rgba(${c},${p.a})`); g.addColorStop(1, `rgba(${c},0)`);
      cx.fillStyle = g; cx.fillRect(0, 0, S, S);
    });
  }
  function frame(now) {
    raf = 0;
    if (!document.body.classList.contains("welcome-mode") || document.hidden) return;
    const dt = Math.min(.05, Math.max(0, (now - last) / 1000)); last = now; t += dt;
    const aim = ptr || { x: .3 + Math.sin(t * .21) * .15, y: .35 + Math.cos(t * .17) * .12 };
    const k = 1 - Math.pow(.15, dt);
    follow.x += (aim.x - follow.x) * k; follow.y += (aim.y - follow.y) * k;
    draw();
    raf = requestAnimationFrame(frame);
  }
  function run() {
    if (VP.reduced()) { draw(); return; }
    if (!raf) { last = performance.now(); raf = requestAnimationFrame(frame); }
  }
  // fine film grain, drawn once
  const n = document.createElement("canvas"); n.width = n.height = 96;
  const nc = n.getContext("2d"), d = nc.createImageData(96, 96);
  for (let i = 0; i < d.data.length; i += 4) { const v = Math.random() * 255; d.data[i] = d.data[i + 1] = d.data[i + 2] = v; d.data[i + 3] = 255; }
  nc.putImageData(d, 0, 0); $("grain").style.backgroundImage = `url(${n.toDataURL()})`;
  document.querySelector(".main").addEventListener("pointermove", event => {
    const r = canvas.getBoundingClientRect();
    ptr = { x: (event.clientX - r.left) / r.width, y: (event.clientY - r.top) / r.height };
  });
  document.querySelector(".main").addEventListener("pointerleave", () => { ptr = null; });
  document.addEventListener("vp-theme", () => { draw(); run(); });
  document.addEventListener("visibilitychange", run);
  new MutationObserver(run).observe(document.body, { attributes: true, attributeFilter: ["class"] });
  run();
})();

async function loadAccount() {
  const me = await api("/api/me");
  $("whoName").textContent = me.display_name;
  $("avatarInitial").textContent = (me.display_name || me.username).trim().charAt(0).toUpperCase() || "?";
}
loadAccount();
newChat();
