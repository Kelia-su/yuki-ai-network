(function () {
  "use strict";

  // ── Config ──────────────────────────────────────────────────────────────────
  const params = new URLSearchParams(location.search);
  const rawApi = params.get("api") || "";
  const API = (/^https?:\/\//.test(rawApi)
    ? rawApi
    : (location.origin + "/yuki-api")
  ).replace(/\/+$/, "");

  document.getElementById("headApi").textContent = API;

  // ── i18n ────────────────────────────────────────────────────────────────────
  let lang = localStorage.getItem("yuki_explorer_lang") || "en";

  function applyLang() {
    document.querySelectorAll("[data-en][data-zh]").forEach((el) => {
      el.textContent = lang === "zh" ? el.dataset.zh : el.dataset.en;
    });
    document.getElementById("langBtn").textContent = lang === "zh" ? "EN" : "中文";
    document.documentElement.lang = lang;
  }

  document.getElementById("langBtn").addEventListener("click", () => {
    lang = lang === "zh" ? "en" : "zh";
    localStorage.setItem("yuki_explorer_lang", lang);
    applyLang();
  });

  applyLang();

  // ── Helpers ─────────────────────────────────────────────────────────────────
  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function shortHash(h, n = 12) {
    return String(h || "").slice(0, n) + "…";
  }

  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).catch(() => {});
    }
  }

  async function apiFetch(path) {
    const res = await fetch(API + path, { headers: { Accept: "application/json" } });
    if (!res.ok) throw Object.assign(new Error("HTTP " + res.status), { status: res.status });
    return res.json();
  }

  // ── State ───────────────────────────────────────────────────────────────────
  let headHeight = 0;

  // ── Recent blocks table ─────────────────────────────────────────────────────
  async function loadRecentBlocks(topHeight) {
    const tbody = document.getElementById("blocksBody");
    const fetches = [];
    for (let h = topHeight; h >= Math.max(0, topHeight - 19); h--) {
      fetches.push(apiFetch("/block/" + h).catch(() => null));
    }
    const blocks = await Promise.all(fetches);
    tbody.innerHTML = blocks.map((b) => {
      if (!b) return `<tr><td colspan="5" class="note">—</td></tr>`;
      const txCount = (b.txids || []).length;
      const rwCount = (b.reward_ids || b.reward_refs || []).length;
      return `<tr>
        <td><strong>#${esc(b.height)}</strong></td>
        <td class="mono"><span class="hashchip" title="${esc(b.hash)}" data-hash="${esc(b.hash)}">${shortHash(b.hash)}</span></td>
        <td>${esc(txCount)}</td>
        <td>${esc(rwCount)}</td>
        <td>${esc(b.version || "—")}</td>
      </tr>`;
    }).join("");
  }

  // ── Render block detail ──────────────────────────────────────────────────────
  function renderBlock(b) {
    const el = document.getElementById("blockResult");
    el.innerHTML = `
      <div class="k">${lang === "zh" ? "高度" : "Height"}</div><div class="v">#${esc(b.height)}</div>
      <div class="k">${lang === "zh" ? "哈希" : "Hash"}</div><div class="v">${esc(b.hash)}</div>
      <div class="k">${lang === "zh" ? "父块哈希" : "Previous Hash"}</div><div class="v">${esc(b.previous_hash)}</div>
      <div class="k">${lang === "zh" ? "版本" : "Version"}</div><div class="v">${esc(b.version)} (${esc(b.domain || "—")})</div>
      <div class="k">${lang === "zh" ? "出块节点" : "Producer"}</div><div class="v">${esc((b.producer || "").slice(0, 16))}…</div>
      <div class="k">${lang === "zh" ? "App Hash" : "App Hash"}</div><div class="v">${esc(b.app_hash || "—")}</div>
      <div class="k">${lang === "zh" ? "Ledger Root" : "Ledger Root"}</div><div class="v">${esc(b.ledger_root || "—")}</div>
      <div class="k">${lang === "zh" ? "交易数" : "Txids"}</div><div class="v">${esc((b.txids || []).length)}</div>
      <div class="k">${lang === "zh" ? "奖励数" : "Reward IDs"}</div><div class="v">${esc((b.reward_ids || []).length)}</div>
    `;
  }

  // ── Render account detail ────────────────────────────────────────────────────
  function renderAccount(a) {
    const el = document.getElementById("acctResult");
    el.innerHTML = `
      <div class="k">${lang === "zh" ? "地址" : "Address"}</div><div class="v">yki1${esc(a.address)}</div>
      <div class="k">${lang === "zh" ? "余额" : "Balance"}</div><div class="v" style="color:var(--green);font-weight:800;">${esc(a.balance)} tYUKI</div>
      <div class="k">${lang === "zh" ? "余额状态" : "Scope"}</div><div class="v">${esc(a.balance_scope || "—")}</div>
      <div class="k">${lang === "zh" ? "密钥版本" : "Key Version"}</div><div class="v">${esc(a.key_version)}</div>
      <div class="k">${lang === "zh" ? "下一 Nonce" : "Next Nonce"}</div><div class="v">${esc(a.next_nonce)}</div>
    `;
  }

  // ── Load head + recent blocks ────────────────────────────────────────────────
  async function refresh() {
    const badge = document.getElementById("headInfo");
    try {
      const [net, head] = await Promise.all([
        apiFetch("/network"),
        apiFetch("/head"),
      ]);
      headHeight = Number(head.height) || 0;
      document.getElementById("headHeight").textContent = "#" + headHeight + " (" + (net.blocks || "?") + " blocks)";
      document.getElementById("headHash").textContent = shortHash(head.hash, 16) + "  [click to copy]";
      document.getElementById("headHash").style.cursor = "pointer";
      document.getElementById("headHash").onclick = () => copyText(head.hash);
      document.getElementById("headNetwork").textContent = net.network + " · " + net.mode;
      document.getElementById("headDay").textContent = "Day " + net.day + " · " + net.clock_mode;
      badge.textContent = lang === "zh" ? "已连接 ✓" : "Live ✓";
      badge.className = "badge live";
      document.getElementById("status-line").textContent =
        lang === "zh"
          ? "每 15 秒自动刷新，最后同步：" + new Date().toLocaleTimeString()
          : "Auto-refreshes every 15 s. Last sync: " + new Date().toLocaleTimeString();
      await loadRecentBlocks(headHeight);
    } catch (err) {
      badge.textContent = lang === "zh" ? "离线" : "Offline";
      badge.className = "badge off";
      console.error(err);
    }
  }

  // ── Block lookup ─────────────────────────────────────────────────────────────
  document.getElementById("blockBtn").addEventListener("click", async () => {
    const h = parseInt(document.getElementById("blockInput").value, 10);
    const el = document.getElementById("blockResult");
    if (!Number.isInteger(h) || h < 0) {
      el.innerHTML = `<div class="k" style="color:#a33;">Error</div><div class="v">${lang === "zh" ? "高度无效：请输入非负整数。" : "Invalid height: enter a non-negative integer."}</div>`;
      return;
    }
    el.innerHTML = `<div class="k">…</div><div class="v note">${lang === "zh" ? "查询中…" : "Loading…"}</div>`;
    try {
      const b = await apiFetch("/block/" + h);
      renderBlock(b);
    } catch (e) {
      el.innerHTML = `<div class="k" style="color:#a33;">Error</div><div class="v">${esc(e.message)}</div>`;
    }
  });

  // ── Account lookup ───────────────────────────────────────────────────────────
  document.getElementById("acctBtn").addEventListener("click", async () => {
    let addr = document.getElementById("acctInput").value.trim().toLowerCase();
    if (addr.startsWith("yki1")) addr = addr.slice(4);
    if (!/^[0-9a-f]{64}$/.test(addr)) {
      document.getElementById("acctResult").innerHTML =
        `<div class="k" style="color:#a33;">Error</div><div class="v">${lang === "zh" ? "地址格式不正确，请输入 64 位十六进制或 yki1… 前缀地址。" : "Invalid address: expected 64 hex chars or yki1… prefix."}</div>`;
      return;
    }
    const el = document.getElementById("acctResult");
    el.innerHTML = `<div class="k">…</div><div class="v note">${lang === "zh" ? "查询中…" : "Loading…"}</div>`;
    try {
      const a = await apiFetch("/account/" + addr);
      renderAccount(a);
    } catch (e) {
      const msg = e.status === 404
        ? (lang === "zh" ? "该地址未在链上注册。" : "Address not registered on chain.")
        : esc(e.message);
      el.innerHTML = `<div class="k" style="color:#a33;">Error</div><div class="v">${msg}</div>`;
    }
  });

  // ── Enter key support ────────────────────────────────────────────────────────
  document.getElementById("blockInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") document.getElementById("blockBtn").click();
  });
  document.getElementById("acctInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") document.getElementById("acctBtn").click();
  });

  // ── Delegated copy-hash listener (replaces inline onclick) ──────────────────
  document.addEventListener("click", (e) => {
    const chip = e.target.closest("[data-hash]");
    if (chip) copyText(chip.dataset.hash);
  });

  // ── Init + timer ─────────────────────────────────────────────────────────────
  refresh();
  setInterval(refresh, 15000);
})();
