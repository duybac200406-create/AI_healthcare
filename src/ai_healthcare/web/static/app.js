// bucki web UI. All text from the server is inserted with textContent
// (never innerHTML), so user and model text cannot inject markup.
"use strict";

const TABS = [
  { id: "health", label: "Hỏi đáp sức khỏe", icon: "🩺", placeholder: "Hỏi về một bệnh, cách phòng ngừa, xét nghiệm…",
    examples: ["Bệnh tăng huyết áp có nguy hiểm không?", "Thiếu máu do thiếu sắt có biểu hiện gì?", "Hen phế quản khác COPD như thế nào?"] },
  { id: "symptom", label: "Triệu chứng", icon: "🤒", placeholder: "Mô tả triệu chứng: ở đâu, từ khi nào, mức độ…",
    examples: ["Tôi bị đau đầu âm ỉ từ sáng, hơi buồn nôn", "Con tôi sốt 38,5 độ từ tối qua", "Tôi ho khan kéo dài hai tuần nay"] },
  { id: "medication", label: "Thuốc", icon: "💊", placeholder: "Hỏi về một thuốc: công dụng, liều, tác dụng phụ, tương tác…",
    examples: ["Paracetamol uống tối đa bao nhiêu một ngày?", "Uống ibuprofen cùng aspirin được không?", "Metformin có tác dụng phụ gì?"] },
  { id: "talk", label: "Tâm sự", icon: "💬", placeholder: "Chia sẻ điều bạn đang cảm thấy…",
    examples: ["Dạo này mình áp lực công việc quá", "Mình thấy cô đơn khi sống xa nhà", "Làm sao để bớt lo âu trước kỳ thi?"] },
];
const TAB_BY_ID = Object.fromEntries(TABS.map(t => [t.id, t]));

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
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" }, ...options,
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

// ---------------------------------------------------------------- tabs
function renderTabs() {
  const tabs = $("tabs");
  tabs.replaceChildren();
  for (const tab of TABS) {
    const button = el("button", "tab");
    button.type = "button";
    button.setAttribute("role", "tab");
    button.setAttribute("aria-selected", String(tab.id === currentTab));
    button.append(el("span", null, tab.icon), el("span", null, tab.label));
    button.addEventListener("click", () => selectTab(tab.id));
    tabs.append(button);
  }
  $("input").placeholder = TAB_BY_ID[currentTab].placeholder;
  const examples = $("examples");
  examples.replaceChildren();
  for (const text of TAB_BY_ID[currentTab].examples) {
    const chip = el("button", "example", text);
    chip.type = "button";
    chip.addEventListener("click", () => { $("input").value = text; send(); });
    examples.append(chip);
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

function sourcesList(sources, title) {
  const details = el("details", "sources");
  details.append(el("summary", null, `${title} (${sources.length})`));
  for (const s of sources) {
    const row = el("div", "source");
    row.append(document.createTextNode(`[${s.n}] ${s.title} · ${s.source}`));
    if (s.url && /^https?:\/\//.test(s.url)) {
      const link = el("a", null, " mở nguồn");
      link.href = s.url; link.target = "_blank"; link.rel = "noopener noreferrer";
      row.append(document.createTextNode(" —"), link);
    }
    if (s.excerpt) row.append(el("blockquote", null, s.excerpt));
    details.append(row);
  }
  return details;
}

function claimsList(claims) {
  const list = el("ul");
  for (const claim of claims) {
    const item = el("li", null, claim.text);
    for (const n of claim.refs) item.append(el("span", "ref", String(n)));
    list.append(item);
  }
  return list;
}

function renderBlock(block) {
  const box = el("div", "block");
  switch (block.type) {
    case "alert":
      box.classList.add(block.level === "emergency" ? "alert-emergency" : "alert-urgent");
      box.append(el("div", "block-title", block.level === "emergency" ? "Cấp cứu – gọi 115" : "Nên đi khám trong hôm nay"));
      paragraphs(box, block.text);
      break;
    case "psychology":
      box.classList.add(`level-${block.level}`);
      box.append(el("div", "block-title", "Tâm sự"));
      paragraphs(box, block.text);
      break;
    case "medication":
    case "medical": {
      const label = block.type === "medical" ? "Hỏi đáp sức khỏe" : "Thuốc";
      box.append(el("div", "block-title", label));
      if (block.claims.length) {
        box.append(claimsList(block.claims));
        if (block.sources.length) box.append(sourcesList(block.sources, block.type === "medical" ? "Nguồn tham khảo" : "Nguồn dữ liệu thuốc"));
      } else if (block.text) {
        box.classList.add("level-info");
        paragraphs(box, block.text);
      }
      for (const notice of block.notices || []) box.append(el("div", "notice", notice));
      break;
    }
    case "questions": {
      box.classList.add("questions");
      if (block.intro) box.append(el("div", "block-title", block.intro));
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

function appendUser(text) {
  const row = el("div", "msg user");
  row.append(el("div", "bubble", text));
  $("thread").append(row);
}

function appendAssistant(reply) {
  const row = el("div", "msg assistant");
  const avatar = el("img", "avatar"); avatar.src = "/static/logo.svg"; avatar.alt = "";
  const body = el("div", "assistant-body");
  for (const block of reply.blocks || []) body.append(renderBlock(block));
  const meta = reply.meta || {};
  if (meta.agent_labels && meta.agent_labels.length) {
    const line = el("div", "meta");
    for (const label of meta.agent_labels) line.append(el("span", "chip-agent", label));
    if (meta.latency_ms) line.append(document.createTextNode(` ${(meta.latency_ms / 1000).toFixed(1)} giây`));
    body.append(line);
  }
  row.append(avatar, body);
  $("thread").append(row);
  return row;
}

function appendTyping() {
  const row = el("div", "msg assistant");
  const avatar = el("img", "avatar"); avatar.src = "/static/logo.svg"; avatar.alt = "";
  const body = el("div", "typing");
  const dots = el("span", "dots"); dots.append(el("span"), el("span"), el("span"));
  const label = el("span", null, "bucki đang tra cứu…");
  body.append(dots, label);
  row.append(avatar, body);
  $("thread").append(row);
  const started = Date.now();
  const timer = setInterval(() => { label.textContent = `bucki đang tra cứu… ${Math.round((Date.now() - started) / 1000)} giây`; }, 1000);
  return () => { clearInterval(timer); row.remove(); };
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
    item.append(el("span", null, (TAB_BY_ID[c.tab] || TABS[0]).icon), el("span", "t", c.title));
    const del = el("span", "del", "✕"); del.title = "Xóa";
    del.addEventListener("click", async event => {
      event.stopPropagation();
      await api(`/api/conversations/${c.id}`, { method: "DELETE" });
      if (c.id === currentId) newChat(); else refreshHistory();
    });
    item.append(del);
    item.addEventListener("click", () => openConversation(c.id));
    nav.append(item);
  }
}

async function openConversation(id) {
  const data = await api(`/api/conversations/${id}`);
  currentId = data.id; currentTab = data.tab;
  renderTabs();
  $("thread").replaceChildren();
  for (const m of data.messages) m.role === "user" ? appendUser(m.text) : appendAssistant(m);
  setMode(data.messages.length > 0);
  $("topTitle").textContent = data.title;
  $("sidebar").classList.remove("open");
  scrollDown();
  refreshHistory();
}

function newChat() {
  currentId = null;
  $("thread").replaceChildren();
  $("topTitle").textContent = "bucki";
  setMode(false);
  renderTabs();
  refreshHistory();
  $("input").focus();
}

// ---------------------------------------------------------------- send
async function send() {
  const input = $("input");
  const text = input.value.trim();
  if (!text || busy) return;
  busy = true; $("send").disabled = true;
  input.value = ""; autosize();
  setMode(true);
  appendUser(text);
  const stopTyping = appendTyping();
  scrollDown();
  try {
    if (!currentId) {
      const created = await api("/api/conversations", { method: "POST", body: JSON.stringify({ tab: currentTab }) });
      currentId = created.id;
    }
    const data = await api(`/api/conversations/${currentId}/messages`, { method: "POST", body: JSON.stringify({ message: text }) });
    stopTyping();
    appendAssistant(data.reply);
    $("topTitle").textContent = data.conversation.title;
    refreshHistory();
  } catch (error) {
    stopTyping();
    appendAssistant({ blocks: [{ type: "text", level: "warning", text: "Không kết nối được máy chủ bucki. Vui lòng thử lại." }] });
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
newChat();
