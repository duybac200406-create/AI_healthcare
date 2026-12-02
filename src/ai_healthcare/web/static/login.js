"use strict";

const $ = id => document.getElementById(id);
let mode = "login";

function setMode(next) {
  mode = next;
  $("tabLogin").setAttribute("aria-selected", String(mode === "login"));
  $("tabRegister").setAttribute("aria-selected", String(mode === "register"));
  for (const el of document.querySelectorAll(".register-only")) el.hidden = mode !== "register";
  $("password").autocomplete = mode === "register" ? "new-password" : "current-password";
  $("submit").textContent = mode === "register" ? "Tạo tài khoản" : "Đăng nhập";
  $("error").textContent = "";
}

async function submit(event) {
  event.preventDefault();
  const username = $("username").value.trim();
  const password = $("password").value;
  $("error").textContent = "";
  if (mode === "register" && password !== $("password2").value) {
    $("error").textContent = "Hai mật khẩu chưa khớp.";
    return;
  }
  const body = { username, password };
  if (mode === "register") body.display_name = $("displayName").value.trim();
  $("submit").disabled = true;
  try {
    const response = await fetch(`/api/auth/${mode}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const data = await response.json();
    if (!response.ok) { $("error").textContent = data.error || "Không thực hiện được. Vui lòng thử lại."; return; }
    // New accounts go to the profile form first; it can be skipped.
    window.location.href = mode === "register" || data.profile_empty ? "/profile?welcome=1" : "/";
  } catch (error) {
    $("error").textContent = "Không kết nối được máy chủ.";
  } finally {
    $("submit").disabled = false;
  }
}

$("tabLogin").addEventListener("click", () => setMode("login"));
$("tabRegister").addEventListener("click", () => setMode("register"));
$("authForm").addEventListener("submit", submit);
setMode("login");
$("username").focus();
