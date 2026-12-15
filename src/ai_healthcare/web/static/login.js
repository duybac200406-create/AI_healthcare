"use strict";

const $ = id => document.getElementById(id);
let mode = "login";

function setMode(next) {
  mode = next;
  $("tabLogin").setAttribute("aria-selected", String(mode === "login"));
  $("tabRegister").setAttribute("aria-selected", String(mode === "register"));
  $("authPill").style.transform = mode === "register" ? "translateX(100%)" : "none";
  for (const el of document.querySelectorAll(".register-only")) el.hidden = mode !== "register";
  $("password").autocomplete = mode === "register" ? "new-password" : "current-password";
  $("submit").textContent = mode === "register" ? "Tạo tài khoản" : "Đăng nhập";
  $("error").textContent = "";
  for (const input of document.querySelectorAll(".auth-form input")) VP.markField(input, "");
}

// Field checks before sending; the first wrong field is brought into view.
// Lucian UX/UI Prompt #244 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#244 (adapted)
function check() {
  const problems = [];
  if (!$("username").value.trim()) problems.push([$("username"), "Hãy nhập tên đăng nhập."]);
  if (!$("password").value) problems.push([$("password"), "Hãy nhập mật khẩu."]);
  else if (mode === "register" && $("password").value.length < 8) problems.push([$("password"), "Mật khẩu cần ít nhất 8 ký tự."]);
  if (mode === "register" && $("password").value !== $("password2").value) problems.push([$("password2"), "Hai mật khẩu chưa khớp."]);
  for (const input of document.querySelectorAll(".auth-form input")) VP.markField(input, "");
  for (const [input, message] of problems) VP.markField(input, message);
  if (problems.length) { VP.jumpTo(problems[0][0]); return false; }
  return true;
}

function busy(on) {
  const button = $("submit");
  button.disabled = on;
  if (on) {
    button.replaceChildren(Object.assign(document.createElement("span"), { className: "spinner" }),
                           document.createTextNode(mode === "register" ? "Đang tạo tài khoản…" : "Đang đăng nhập…"));
  } else {
    button.textContent = mode === "register" ? "Tạo tài khoản" : "Đăng nhập";
  }
}

// Card feedback: shake on error, a ring and a check on success.
// Lucian UX/UI Prompt #062 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#062 (adapted)
async function submit(event) {
  event.preventDefault();
  $("error").textContent = "";
  if (!check()) return;
  const body = { username: $("username").value.trim(), password: $("password").value };
  if (mode === "register") body.display_name = $("displayName").value.trim();
  busy(true);
  let ok = false;
  try {
    const response = await fetch(`/api/auth/${mode}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const data = await response.json();
    if (!response.ok) {
      $("error").textContent = data.error || "Không thực hiện được. Vui lòng thử lại.";
      VP.shake($("card"));
      return;
    }
    ok = true;
    $("card").classList.add("ok");
    $("submit").textContent = "✓ Thành công";
    // New accounts go to the profile form first; it can be skipped.
    const next = mode === "register" || data.profile_empty ? "/profile?welcome=1" : "/";
    setTimeout(() => { window.location.href = next; }, VP.reduced() ? 0 : 450);
  } catch (error) {
    $("error").textContent = "Không kết nối được máy chủ.";
    VP.shake($("card"));
  } finally {
    if (!ok) busy(false);
  }
}

$("tabLogin").addEventListener("click", () => setMode("login"));
$("tabRegister").addEventListener("click", () => setMode("register"));
$("authForm").addEventListener("submit", submit);
for (const input of document.querySelectorAll(".auth-form input")) {
  input.addEventListener("input", () => VP.markField(input, ""));
}
setMode("login");
$("username").focus();
