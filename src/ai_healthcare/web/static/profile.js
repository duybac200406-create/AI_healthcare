// Simulated medical profile form. Text from the server is inserted with
// textContent only.
"use strict";

const $ = id => document.getElementById(id);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
};

const state = { allergies: [], current_medications: [], chronic_conditions: [] };

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  if (response.status === 401) { window.location.href = "/login"; throw new Error("unauthorized"); }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new Error("request failed"), { data });
  return data;
}

// ---------------------------------------------------------------- chips
function renderChips(list) {
  const box = $(list);
  box.replaceChildren();
  if (!state[list].length) { box.append(el("span", "chips-empty", "Chưa ghi")); return; }
  state[list].forEach((item, index) => {
    const chip = el("span", "chip");
    if (typeof item === "string") {
      chip.append(el("span", null, item));
    } else {
      chip.append(el("span", null, item.term || item.text));
      chip.append(el("span", item.rxcui ? "badge ok" : "badge", item.rxcui ? "đã đối chiếu" : "chưa đối chiếu"));
    }
    const remove = el("button", "chip-x", "×");
    remove.type = "button"; remove.title = "Xóa";
    remove.addEventListener("click", () => { state[list].splice(index, 1); renderChips(list); });
    chip.append(remove);
    box.append(chip);
  });
}

function addItem(list, item) {
  const key = (item.rxcui || item.text).toLowerCase();
  if (state[list].some(x => (x.rxcui || x.text).toLowerCase() === key)) return;
  if (state[list].length >= 20) { $("error").textContent = "Tối đa 20 mục."; return; }
  state[list].push(item);
  renderChips(list);
}

// ------------------------------------------------------------- resolving
async function resolve(entry) {
  const list = entry.dataset.list;
  const input = entry.querySelector("input");
  const text = input.value.trim();
  const box = document.querySelector(`.candidates[data-for="${list}"]`);
  box.replaceChildren();
  if (!text) return;
  box.append(el("span", "hint", "Đang đối chiếu với RxNorm…"));
  let data;
  try { data = await api("/api/profile/resolve", { method: "POST", body: JSON.stringify({ text }) }); }
  catch (error) { box.replaceChildren(el("span", "form-error", "Không đối chiếu được lúc này.")); return; }
  box.replaceChildren();
  const pick = (label, item, cls) => {
    const button = el("button", cls, label);
    button.type = "button";
    button.addEventListener("click", () => { addItem(list, item); box.replaceChildren(); input.value = ""; });
    box.append(button);
  };
  for (const m of data.exact) pick(`✓ ${m.term}`, { text, term: m.term, rxcui: m.rxcui }, "candidate exact");
  for (const s of data.suggestions) pick(`Có phải: ${s.term}?`, { text, term: s.term, rxcui: s.rxcui }, "candidate");
  if (!data.exact.length && !data.suggestions.length) box.append(el("span", "hint", "Không tìm thấy trong RxNorm."));
  pick("Lưu dạng chữ (không đối chiếu)", { text }, "candidate plain");
}

// ------------------------------------------------------------------ load
function syncFemaleOnly() {
  const female = $("sex").value === "nữ";
  $("femaleOnly").hidden = !female;
  if (!female) { $("pregnant").checked = false; $("breastfeeding").checked = false; }
}

async function load() {
  if (new URLSearchParams(location.search).get("welcome")) $("welcomeBanner").hidden = false;
  const profile = await api("/api/profile");
  $("dob").value = profile.date_of_birth || "";
  $("dob").max = new Date().toISOString().slice(0, 10);
  $("sex").value = profile.sex || "";
  $("pregnant").checked = profile.pregnant;
  $("breastfeeding").checked = profile.breastfeeding;
  state.allergies = profile.allergies;
  state.current_medications = profile.current_medications;
  state.chronic_conditions = profile.chronic_conditions;
  ["allergies", "current_medications", "chronic_conditions"].forEach(renderChips);
  syncFemaleOnly();
}

async function save(event) {
  event.preventDefault();
  $("error").textContent = ""; $("saved").textContent = "";
  // A birth date in the future is caught here and the field is brought into view.
  // Lucian UX/UI Prompt #244 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#244 (adapted)
  VP.markField($("dob"), "");
  if ($("dob").value && $("dob").value > new Date().toISOString().slice(0, 10)) {
    VP.markField($("dob"), "Ngày sinh không thể ở tương lai.");
    VP.jumpTo($("dob"));
    return;
  }
  const body = {
    date_of_birth: $("dob").value || null,
    sex: $("sex").value || null,
    pregnant: $("pregnant").checked,
    breastfeeding: $("breastfeeding").checked,
    allergies: state.allergies,
    current_medications: state.current_medications,
    chronic_conditions: state.chronic_conditions,
  };
  $("save").disabled = true;
  try {
    await api("/api/profile", { method: "PUT", body: JSON.stringify(body) });
    $("saved").textContent = "Đã lưu hồ sơ.";
    VP.toast("Đã lưu hồ sơ y tế.", { face: "/static/character/bust-success.webp" });
  } catch (error) {
    $("error").textContent = "Chưa lưu được: hãy kiểm tra ngày sinh (không ở tương lai) và mục mang thai/cho con bú (chỉ khi giới tính là Nữ).";
    VP.shake($("error"));
  } finally {
    $("save").disabled = false;
  }
}

for (const entry of document.querySelectorAll(".item-entry[data-list]")) {
  entry.querySelector(".resolve").addEventListener("click", () => resolve(entry));
  entry.querySelector("input").addEventListener("keydown", event => {
    if (event.key === "Enter") { event.preventDefault(); resolve(entry); }
  });
}
$("addCondition").addEventListener("click", () => {
  const value = $("conditionInput").value.trim();
  if (value && !state.chronic_conditions.includes(value) && state.chronic_conditions.length < 20) {
    state.chronic_conditions.push(value); renderChips("chronic_conditions");
  }
  $("conditionInput").value = "";
});
$("conditionInput").addEventListener("keydown", event => {
  if (event.key === "Enter") { event.preventDefault(); $("addCondition").click(); }
});
$("sex").addEventListener("change", syncFemaleOnly);
$("profileForm").addEventListener("submit", save);
load();
