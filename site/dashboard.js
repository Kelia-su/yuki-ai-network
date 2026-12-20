
    (function () {
      // ================= EXACT 12-DECIMAL BIGINT MATH =================
      const DECIMALS = 12;
      const SCALE = 1000000000000n;

      function parseYuki12(str) {
        const clean = String(str || "0").trim();
        const neg = clean.startsWith("-");
        const body = neg ? clean.slice(1) : clean;
        const parts = body.split(".");
        const whole = BigInt(parts[0] || "0");
        const fracRaw = (parts[1] || "").slice(0, DECIMALS).padEnd(DECIMALS, "0");
        const frac = BigInt(fracRaw);
        const val = whole * SCALE + frac;
        return neg ? -val : val;
      }

      function formatYuki12(bigVal, fixedDp = 12) {
        const neg = bigVal < 0n;
        const abs = neg ? -bigVal : bigVal;
        const whole = abs / SCALE;
        const frac = (abs % SCALE).toString().padStart(DECIMALS, "0");
        const shownFrac = fixedDp < DECIMALS ? frac.slice(0, fixedDp) : frac;
        return (neg ? "-" : "") + whole.toString() + "." + shownFrac;
      }

      function normalizeHexAddress(input) {
        let s = String(input || "").trim().toLowerCase();
        if (s.startsWith("yki1")) s = s.slice(4);
        return s;
      }

      function isValidHexAddress(hex) {
        return /^[0-9a-f]{64}$/.test(hex);
      }

      function formatDisplayAddress(hex, short = false) {
        const full = "yki1" + hex;
        if (!short) return full;
        return full.slice(0, 12) + "..." + full.slice(-6);
      }

      // ================= SPEC SNAPSHOT DATA =================
      const DEMO_NODES = [
        {
          id: 1,
          name: "worker-101",
          gpu: "RTX 3080 (Windows)",
          address: "cabe866b3e072f9aa1224ed04146639b057caaf1c7b86c1ede7e3ace1634e2b7",
          tflops: 29.8,
          vram: "— / 10 GB",
          tps: "—",
          status: "training",
          balance: "9.400000000000",
          key_version: 1,
          next_nonce: 0
        },
        {
          id: 2,
          name: "worker-154",
          gpu: "RTX 3080 (Linux)",
          address: "f741e90670b5ba14032e0ed97746a4f9e6500a0d9e54e944e0219d8dc61d5436",
          tflops: 29.8,
          vram: "— / 10 GB",
          tps: "—",
          status: "training",
          balance: "9.400000000000",
          key_version: 1,
          next_nonce: 0
        },
        {
          id: 3,
          name: "worker-103",
          gpu: "RTX 3070 (Windows)",
          address: "ada6dac17f39469139d44e5dce2b9f2ebc265d24eb4cc60ac50ff68680a80a0e",
          tflops: 20.3,
          vram: "— / 8 GB",
          tps: "—",
          status: "online",
          balance: "3.133333333333",
          key_version: 1,
          next_nonce: 0
        }
      ];

      const SPEC_NETWORK = {
        network: "yuki-testnet",
        mode: "native-testnet",
        production: false,
        chain_id: "--",
        height: 0,
        blocks: 1,
        day: 0,
        clock_mode: "live",
        manual_clock: false,
        producer: "待连接实时节点后同步"
      };

      const SPEC_HEAD_BLOCK = {
        domain: "yuki-native-block/v4",
        hash: "待连接实时 API 后加载最新区块哈希",
        height: 0,
        previous_hash: "0".repeat(64),
        app_hash: "--",
        ledger_root: "--",
        model_root: "--",
        params_hash: "--",
        tx_root: "--",
        txids: [],
        reward_ids: [],
        reward_refs: [],
        producer: "--",
        signature: "--",
        version: 4
      };

      // ================= STATE =================
      const state = {
        view: "home",
        consoleTab: "overview",
        simRunning: true,
        apiBaseUrl: location.origin + "/yuki-api", // same-origin relative — works on any domain
        apiLive: false,
        network: { ...SPEC_NETWORK },
        headBlock: { ...SPEC_HEAD_BLOCK },
        selectedBlock: { ...SPEC_HEAD_BLOCK },
        onlineNodes: 3, // real: derived from DEMO_NODES.length via API
        networkTflops: 79.9, // real: 29.8+29.8+20.3
        walletConnected: false,
        walletAddress: "",
        chartRange: "1H",
        nodes: DEMO_NODES.map((w) => ({ ...w })),
        jobs: [
          { id: "JB-0142", model: "Yuki Genesis 0.2 (316M)", progress: "Round 142 · Step 48/64", vram: "≥ 8GB (AMP)", reward: "4.700000000000 tYUKI", status: "训练中" },
          { id: "JB-0141", model: "Yuki 开源基座预训练 (316M)", progress: "Round 141 · 已验算", vram: "≥ 8GB", reward: "3.133333333333 tYUKI", status: "已结算" },
          { id: "JB-0140", model: "Yuki 公开语料对齐微调", progress: "Round 140 · 已锚定", vram: "≥ 8GB", reward: "3.133333333333 tYUKI", status: "已结算" }
        ],
        rewardsList: [
          { window_id: "tyuki-window-1", day: 0, account: "cabe866b3e072f9aa1224ed04146639b057caaf1c7b86c1ede7e3ace1634e2b7", amount: "4.700000000000", status: "confirmed" },
          { window_id: "tyuki-window-1", day: 0, account: "f741e90670b5ba14032e0ed97746a4f9e6500a0d9e54e944e0219d8dc61d5436", amount: "4.700000000000", status: "confirmed" },
          { window_id: "tyuki-window-2", day: 1, account: "cabe866b3e072f9aa1224ed04146639b057caaf1c7b86c1ede7e3ace1634e2b7", amount: "4.700000000000", status: "confirmed" },
          { window_id: "tyuki-window-2", day: 1, account: "f741e90670b5ba14032e0ed97746a4f9e6500a0d9e54e944e0219d8dc61d5436", amount: "4.700000000000", status: "confirmed" },
          { window_id: "tyuki-window-3", day: 2, account: "cabe866b3e072f9aa1224ed04146639b057caaf1c7b86c1ede7e3ace1634e2b7", amount: "3.133333333333", status: "frozen" },
          { window_id: "tyuki-window-3", day: 2, account: "f741e90670b5ba14032e0ed97746a4f9e6500a0d9e54e944e0219d8dc61d5436", amount: "3.133333333333", status: "frozen" },
          { window_id: "tyuki-window-3", day: 2, account: "ada6dac17f39469139d44e5dce2b9f2ebc265d24eb4cc60ac50ff68680a80a0e", amount: "3.133333333333", status: "frozen" }
        ],
        series: {
          "1H": [79.9, 79.9, 79.9, 79.9, 79.9, 79.9, 79.9, 79.9],
          "24H": [79.9, 79.9, 79.9, 79.9, 79.9, 79.9, 79.9, 79.9],
          "7D": [79.9, 79.9, 79.9, 79.9, 79.9, 79.9, 79.9, 79.9]
        },
        labels: {
          "1H": ["-35m", "-30m", "-25m", "-20m", "-15m", "-10m", "-5m", "现在"],
          "24H": ["00:00", "03:00", "06:00", "09:00", "12:00", "15:00", "18:00", "现在"],
          "7D": ["D-6", "D-5", "D-4", "D-3", "D-2", "昨天", "今日", "现在"]
        },
        calc: {
          tflops: 16.2,
          count: 1,
          hours: 12,
          dailyEmission: 1000
        }
      };

      const statusMeta = {
        training: { text: "训练中", cls: "training", next: "online" },
        online: { text: "在线", cls: "online", next: "standby" },
        standby: { text: "待机", cls: "standby", next: "training" }
      };

      const mascotQuips = {
        welding: "火花四溅！正在给 DiLoCo 节点做最后一步焊锡调试~",
        wave: "欢迎来到 YUKI AI！零预挖、零保证金，一起用闲置显卡训练开源大模型吧！",
        sit: "嘘——我正在盯着 5 区块确认，12 位小数精确结算一分不少！",
        console: "监控台一切正常！BFT 聚合已开启，恶意梯度统统弹飞~",
        noodles: "一边吃泡面一边看算力曲线慢慢往上爬，最舒服了！",
        study: "白皮书 v0.8 和 Nginx 反向代理配置都整理好啦，一键复制就能上线！",
        logo: "YUKI AI 纪念币徽章！尾巴上的双蝴蝶结是正品防伪标志哦~"
      };

      let computeChart = null;
      let lossChart = null;
      let emissionChart = null;
      let simTimer = null;
      let toastTimer = null;

      // ================= API CLIENT (SAFE HTTPS / RELATIVE PROXY ONLY) =================
      function isSafeProxyUrl(url) {
        if (!url) return false;
        return url.startsWith("https://") || url.startsWith("/");
      }

      async function apiGet(path) {
        if (!isSafeProxyUrl(state.apiBaseUrl)) {
          return { ok: false, fallback: true };
        }
        const base = state.apiBaseUrl.replace(/\/+$/, "");
        try {
          const res = await fetch(base + path, { method: "GET", headers: { Accept: "application/json" } });
          if (res.status === 404) return { ok: false, status: 404 };
          if (!res.ok) return { ok: false, status: res.status };
          const data = await res.json();
          return { ok: true, data };
        } catch (err) {
          return { ok: false, error: err.message };
        }
      }

      async function syncLiveNetworkAndHead(silent = false) {
        if (!isSafeProxyUrl(state.apiBaseUrl)) {
          state.apiLive = false;
          renderChainBar();
          if (!silent) showToast("当前为测试网快照模式，可在顶部配置 HTTPS 反代连接实时节点");
          return;
        }
        const [netRes, headRes] = await Promise.all([apiGet("/network"), apiGet("/head")]);
        if (netRes.ok && netRes.data) {
          state.network = netRes.data;
          state.apiLive = true;
        } else {
          state.apiLive = false;
          if (!silent) showToast("无法连接反代 API，已自动保留快照数据");
          renderChainBar();
          return;
        }
        if (headRes.ok && headRes.data) {
          state.headBlock = headRes.data;
          state.selectedBlock = headRes.data;
          document.getElementById("blockHeightInput").value = headRes.data.height;
        }
        // Also refresh known worker balances via GET /account/{addr}
        await Promise.all(state.nodes.map(async (node) => {
          if (!node.address) return;
          const accRes = await apiGet("/account/" + node.address);
          if (accRes.ok && accRes.data && accRes.data.balance) {
            node.balance = accRes.data.balance;
            node.next_nonce = accRes.data.next_nonce;
            node.key_version = accRes.data.key_version;
          }
        }));
        renderChainBar();
        renderNodes();
        renderBlockExplorer();
        if (!silent) showToast(`已同步实时链状态：高度 #${state.network.height} (Day ${state.network.day})`);
      }

      async function fetchBlockByHeight(height) {
        const parsed = Number(height);
        if (!Number.isInteger(parsed) || parsed < 0) {
          document.getElementById("blockHeightInput").value = "";
          showToast("高度无效：请输入非负整数。");
          return;
        }
        const h = Math.max(0, Math.min(parsed, state.network.height));
        document.getElementById("blockHeightInput").value = h;
        if (state.apiLive) {
          const res = await apiGet("/block/" + h);
          if (res.ok && res.data) {
            state.selectedBlock = res.data;
            renderBlockExplorer();
            return;
          }
        }
        // Snapshot synthesis for heights 0..19 preserving exact spec block #19
        if (h === state.headBlock.height) {
          state.selectedBlock = { ...state.headBlock };
        } else {
          const tag = h.toString(16).padStart(4, "0");
          state.selectedBlock = {
            domain: "yuki-native-block/v4",
            hash: `b10c${tag}9e2a4f8c1d7b3a5e6f8a9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b`,
            height: h,
            previous_hash: h === 0 ? "0".repeat(64) : `b10c${(h - 1).toString(16).padStart(4, "0")}9e2a4f8c1d7b3a5e6f8a9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b`,
            app_hash: `a99b${tag}501a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d`,
            ledger_root: `e89c${tag}3a261b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c`,
            model_root: `afb2${tag}30914e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f`,
            params_hash: "d6eeeb4b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f",
            tx_root: "3aa8bbb89c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f",
            txids: h === 5 ? ["tx_demo_05_abc123"] : [],
            reward_ids: [],
            reward_refs: [],
            producer: SPEC_NETWORK.producer,
            signature: `775d${tag}b47f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b`,
            version: 4
          };
        }
        renderBlockExplorer();
      }

      async function lookupAccount(rawInput) {
        const box = document.getElementById("accountLookupResult");
        const hex = normalizeHexAddress(rawInput);
        if (!isValidHexAddress(hex)) {
          box.innerHTML = `<div style="color:#b8324a; font-weight:800;">地址格式不正确：请输入 64 位小写十六进制地址（可选 yki1 前缀）。</div>`;
          return;
        }
        if (state.apiLive) {
          box.innerHTML = `<div class="font-mono">正在向实时节点查询 /account/${escapeHtml(hex.slice(0, 10))}...</div>`;
          const res = await apiGet("/account/" + hex);
          if (res.status === 404) {
            box.innerHTML = `<div style="color:#b8324a; font-weight:800;">404 — 该地址尚未在链上注册。</div>`;
            return;
          }
          if (res.ok && res.data) {
            renderAccountCard(res.data, "实时节点返回");
            return;
          }
        }
        const matched = state.nodes.find((w) => w.address === hex);
        if (matched) {
          renderAccountCard({
            address: matched.address,
            balance: matched.balance,
            balance_scope: "accepted-state",
            key_version: matched.key_version || 1,
            next_nonce: matched.next_nonce || 0
          }, `测试网快照 · ${escapeHtml(matched.name)} (${escapeHtml(matched.gpu)})`);
        } else {
          box.innerHTML = `<div style="color:#b8324a; font-weight:800;">404 — 测试网快照中未找到该地址（尚未注册或未配置实时 API）。</div>`;
        }
      }

      function renderAccountCard(acc, sourceTag) {
        const box = document.getElementById("accountLookupResult");
        box.innerHTML = `
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:8px;">
            <span class="highlight-yellow" style="font-size:0.78rem; font-weight:800;">${escapeHtml(sourceTag)}</span>
            <span class="font-mono" style="font-size:0.76rem; color:var(--ink-soft);">scope: ${escapeHtml(acc.balance_scope)}</span>
          </div>
          <div style="font-size:0.78rem; color:var(--ink-soft); font-weight:800;">展示地址 (yki1 + hex)</div>
          <div class="font-mono" style="font-size:0.76rem; word-break:break-all; margin-bottom:8px;">${escapeHtml(formatDisplayAddress(acc.address))}</div>
          <div style="display:flex; flex-wrap:wrap; justify-content:space-between; gap:10px; align-items:baseline;">
            <div>
              <div style="font-size:0.76rem; color:var(--ink-soft); font-weight:800;">tYUKI 余额 (12 位小数精度)</div>
              <div class="font-mono" style="font-size:1.35rem; font-weight:900; color:var(--green);">${escapeHtml(acc.balance)} tYUKI</div>
            </div>
            <div class="font-mono" style="font-size:0.78rem; color:var(--ink-soft);">
              key_version: ${escapeHtml(acc.key_version)} · next_nonce: ${escapeHtml(acc.next_nonce)}
            </div>
          </div>
        `;
      }

      async function lookupTransaction(txid) {
        const box = document.getElementById("txLookupResult");
        const id = String(txid || "").trim().toLowerCase();
        if (!id) {
          box.innerHTML = `<div style="color:#b8324a; font-weight:800;">请输入交易 ID (txid)。</div>`;
          return;
        }
        if (!/^[0-9a-f]{64}$/.test(id)) {
          box.innerHTML = `<div style="color:#b8324a; font-weight:800;">txid 格式不正确：应为 64 位十六进制（SHA-256）交易摘要。</div>`;
          return;
        }
        if (state.apiLive) {
          box.innerHTML = `<div class="font-mono">正在查询 /transaction/${escapeHtml(id)}...</div>`;
          const res = await apiGet("/transaction/" + encodeURIComponent(id));
          if (res.ok && res.data) {
            renderTxCard(id, res.data, "实时节点回执");
            return;
          }
          if (res.status === 404) {
            box.innerHTML = `<div style="color:#b8324a; font-weight:800;">404 — 未找到该交易回执。</div>`;
            return;
          }
        }
        // API offline or a non-404 error: show an honest failure notice
        // instead of a fabricated demo receipt.
        box.innerHTML = `<div style="color:#b8324a; font-weight:800;">节点离线或查询失败 — 请稍后重试。</div>`;
      }

      function renderTxCard(txid, tx, tag) {
        const box = document.getElementById("txLookupResult");
        const badgeCls = tx.status === "reverted" ? "frozen" : "online";
        box.innerHTML = `
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
            <span class="font-mono" style="font-size:0.78rem; font-weight:800;">${escapeHtml(tag)}</span>
            <span class="node-badge ${badgeCls}">${escapeHtml(tx.status)}</span>
          </div>
          <div class="kv-grid" style="margin-top:4px;">
            <div class="kv-k">交易 ID</div><div class="kv-v">${escapeHtml(txid)}</div>
            <div class="kv-k">所在区块</div><div class="kv-v">#${escapeHtml(tx.block_height)} (${escapeHtml(tx.confirmations)} 确认)</div>
            <div class="kv-k">区块哈希</div><div class="kv-v">${escapeHtml(tx.block_hash)}</div>
          </div>
        `;
      }

      // ================= HELPERS =================
      function escapeHtml(s) {
        return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
      }

      function showToast(msg) {
        const box = document.getElementById("toastBox");
        box.textContent = msg;
        box.classList.add("show");
        if (toastTimer) clearTimeout(toastTimer);
        toastTimer = setTimeout(() => box.classList.remove("show"), 3200);
      }

      function savePrefs() {
        try {
          localStorage.setItem("yuki_ai_wallet", state.walletConnected ? state.walletAddress : "");
          localStorage.setItem("yuki_ai_api_base", state.apiBaseUrl || "");
        } catch (e) {}
      }

      function loadPrefs() {
        try {
          const savedWallet = localStorage.getItem("yuki_ai_wallet");
          if (savedWallet) {
            state.walletConnected = true;
            state.walletAddress = savedWallet;
          }
          const savedApi = localStorage.getItem("yuki_ai_api_base");
          if (savedApi && isSafeProxyUrl(savedApi)) {
            state.apiBaseUrl = savedApi;
          }
        } catch (e) {}
      }

      function copyText(text) {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(() => showToast("已复制到剪贴板！")).catch(() => fallbackCopy(text));
        } else {
          fallbackCopy(text);
        }
      }

      function fallbackCopy(text) {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        try {
          document.execCommand("copy");
          showToast("已复制到剪贴板！");
        } catch (e) {
          showToast("请手动选中命令复制");
        }
        document.body.removeChild(ta);
      }

      // ================= NAVIGATION =================
      function switchView(target) {
        state.view = target;
        document.querySelectorAll(".view-section").forEach((sec) => {
          sec.classList.toggle("active", sec.id === "view-" + target);
        });
        document.querySelectorAll(".nav-link, .mnav-btn").forEach((btn) => {
          btn.classList.toggle("active", btn.dataset.nav === target);
        });
        document.getElementById("mobileDrawer").classList.remove("open");
        window.scrollTo({ top: 0, behavior: "smooth" });

        if (target === "console") {
          setTimeout(() => {
            initComputeChart();
            initLossChart();
          }, 30);
        } else if (target === "rewards") {
          setTimeout(() => {
            initEmissionChart();
            updateCalculator();
          }, 30);
        } else if (target === "explorer") {
          renderBlockExplorer();
        }
      }

      function switchConsoleTab(tab) {
        state.consoleTab = tab;
        document.querySelectorAll(".sidebar-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.ctab === tab);
        });
        document.querySelectorAll(".console-subpanel").forEach((p) => {
          p.classList.toggle("active", p.id === "ctab-" + tab);
        });
        if (tab === "overview") setTimeout(initComputeChart, 30);
        if (tab === "compute") setTimeout(initLossChart, 30);
      }

      // ================= RENDERING =================
      function renderChainBar() {
        document.getElementById("brandNetTag").textContent = state.network.network || "yuki-testnet";
        document.getElementById("barNetwork").textContent = state.network.network || "yuki-testnet";
        document.getElementById("barHeight").textContent = "#" + state.network.height;
        document.getElementById("barBlocks").textContent = state.network.blocks;
        document.getElementById("barDay").textContent = "Day " + state.network.day;
        document.getElementById("barChainId").textContent = state.network.chain_id;
        document.getElementById("barHeadHash").textContent = (state.headBlock.hash || "").slice(0, 10) + "...";
        const swText = document.getElementById("settlementWindowText");
        if (swText) {
          swText.textContent = state.apiLive
            ? `Day ${state.network.day} · Height #${state.network.height}`
            : "待连接";
        }

        document.getElementById("homeHeightVal").textContent = `#${state.network.height} / ${state.network.blocks} 块`;
        document.getElementById("homeDayVal").textContent = `Day ${state.network.day} · 10 tYUKI`;
        document.getElementById("consoleHeightText").textContent = "#" + state.network.height;

        const badge = document.getElementById("openApiModalBtn");
        const txt = document.getElementById("apiModeText");
        if (state.apiLive) {
          badge.classList.add("live");
          txt.textContent = "已连接实时 API · " + state.apiBaseUrl.replace(/^https?:\/\//, "").slice(0, 22);
        } else {
          badge.classList.remove("live");
          txt.textContent = "测试网快照模式 · 配置实时 API ⚙";
        }
      }

      function renderWalletBtn() {
        const btn = document.getElementById("walletBtn");
        if (state.walletConnected) {
          btn.textContent = formatDisplayAddress(normalizeHexAddress(state.walletAddress), true);
          btn.classList.add("btn-pink");
        } else {
          btn.textContent = "连接钱包";
          btn.classList.remove("btn-pink");
        }
      }

      function renderMetrics() {
        const myActive = state.nodes.filter((n) => n.status !== "standby");
        const myTflops = myActive.reduce((acc, n) => acc + n.tflops, 0);
        const totalBalBig = state.nodes.reduce((acc, n) => acc + parseYuki12(n.balance || "0"), 0n);
        const frozenBig = state.rewardsList
          .filter((r) => r.status === "frozen")
          .reduce((acc, r) => acc + parseYuki12(r.amount), 0n);

        // Derive from real nodes (live counts)
        const liveActive = state.nodes.filter(n => n.status !== "standby" && n.address);
        state.onlineNodes = liveActive.length;
        state.networkTflops = Number(liveActive.reduce((s, n) => s + (n.tflops || 0), 0).toFixed(1));
        document.getElementById("kpiNodes").textContent = state.onlineNodes.toLocaleString();
        document.getElementById("kpiTflops").textContent = state.networkTflops.toFixed(1);
        document.getElementById("kpiRewards").textContent = formatYuki12(totalBalBig, 4);
        document.getElementById("pendingRewardsVal").textContent = formatYuki12(frozenBig, 12);
        document.getElementById("myActiveCount").textContent = myActive.length;
        document.getElementById("myTotalCount").textContent = state.nodes.length;
        document.getElementById("myTflopsVal").textContent = myTflops.toFixed(1);
      }

      function renderNodes() {
        const list = document.getElementById("myNodeList");
        list.innerHTML = state.nodes.map((n) => {
          const meta = statusMeta[n.status];
          return `
            <div class="node-row" data-node-id="${n.id}" title="点击切换节点状态">
              <div>
                <div class="node-name">${escapeHtml(n.name)} <span class="font-mono" style="font-size:0.78rem; color:var(--ink-soft);">(${escapeHtml(n.gpu)})</span></div>
                <div class="node-meta font-mono">${escapeHtml(n.balance)} tYUKI · ${n.status === "standby" ? "0.0" : n.tflops.toFixed(1)} TFLOPS</div>
              </div>
              <span class="node-badge ${meta.cls}">${meta.text}</span>
            </div>
          `;
        }).join("");

        const tbody = document.getElementById("telemetryTableBody");
        tbody.innerHTML = state.nodes.map((n) => {
          const meta = statusMeta[n.status];
          return `
            <tr>
              <td><strong>${escapeHtml(n.name)}</strong></td>
              <td class="font-mono" style="font-size:0.78rem;">${n.address ? formatDisplayAddress(n.address, true) : "本地新节点"}</td>
              <td class="font-mono">${escapeHtml(n.gpu)}</td>
              <td class="font-mono" style="color:var(--green); font-weight:800;">${escapeHtml(n.balance)} tYUKI</td>
              <td><span class="node-badge ${meta.cls}">${meta.text}</span></td>
            </tr>
          `;
        }).join("");

        renderMetrics();
      }

      function renderJobs() {
        const tbody = document.getElementById("jobsTableBody");
        tbody.innerHTML = state.jobs.map((j) => `
          <tr>
            <td class="font-mono"><strong>${escapeHtml(j.id)}</strong></td>
            <td>${escapeHtml(j.model)}</td>
            <td class="font-mono">${escapeHtml(j.progress)}</td>
            <td class="font-mono">${escapeHtml(j.vram)}</td>
            <td class="font-mono"><strong>${escapeHtml(j.reward)}</strong></td>
            <td><span class="node-badge ${j.status === "训练中" ? "training" : "online"}">${escapeHtml(j.status)}</span></td>
          </tr>
        `).join("");
      }

      function renderLedger() {
        const tbody = document.getElementById("ledgerTableBody");
        tbody.innerHTML = state.rewardsList.map((r) => `
          <tr>
            <td class="font-mono"><strong>${escapeHtml(r.window_id)}</strong></td>
            <td class="font-mono">Day ${escapeHtml(String(r.day))}</td>
            <td class="font-mono" style="font-size:0.78rem;">${formatDisplayAddress(r.account, true)}</td>
            <td class="font-mono" style="color:var(--green); font-weight:800;">+${escapeHtml(r.amount)} tYUKI</td>
            <td><span class="node-badge ${r.status === "confirmed" ? "online" : "frozen"}">${escapeHtml(r.status)}</span></td>
          </tr>
        `).join("");
      }

      function renderBlockExplorer() {
        const b = state.selectedBlock;
        const maxH = state.network.height;
        const chips = [];
        const start = Math.max(0, maxH - 6);
        for (let h = maxH; h >= start; h--) chips.push(h);
        if (!chips.includes(0)) chips.push(0);

        document.getElementById("quickHeightChips").innerHTML = chips.map((h) => `
          <button class="height-chip ${h === b.height ? "active" : ""}" data-height="${h}">#${h}</button>
        `).join("");

        document.getElementById("blockDetailGrid").innerHTML = `
          <div class="kv-k">区块高度</div><div class="kv-v">#${escapeHtml(b.height)} (version ${escapeHtml(b.version)} · ${escapeHtml(b.domain)})</div>
          <div class="kv-k">区块哈希</div><div class="kv-v">${escapeHtml(b.hash)}</div>
          <div class="kv-k">父块哈希</div><div class="kv-v">${escapeHtml(b.previous_hash)}</div>
          <div class="kv-k">出块节点</div><div class="kv-v">${escapeHtml(b.producer)}</div>
          <div class="kv-k">Ledger Root</div><div class="kv-v">${escapeHtml(b.ledger_root)}</div>
          <div class="kv-k">Model Root</div><div class="kv-v">${escapeHtml(b.model_root)}</div>
          <div class="kv-k">App Hash</div><div class="kv-v">${escapeHtml(b.app_hash)}</div>
          <div class="kv-k">Params Hash</div><div class="kv-v">${escapeHtml(b.params_hash)}</div>
          <div class="kv-k">Tx Root / 数量</div><div class="kv-v">${escapeHtml(b.tx_root)} (${escapeHtml((b.txids || []).length)} txids)</div>
          <div class="kv-k">Reward IDs</div><div class="kv-v">${escapeHtml((b.reward_ids && b.reward_ids.length) ? b.reward_ids.join(", ") : "[]")}</div>
          <div class="kv-k">签名 Signature</div><div class="kv-v">${escapeHtml(b.signature)}</div>
        `;
      }

      // ================= CHARTS =================
      function initComputeChart() {
        const canvas = document.getElementById("computeChart");
        if (!canvas || typeof Chart === "undefined") return;
        const ctx = canvas.getContext("2d");

        if (computeChart) {
          computeChart.data.labels = state.labels[state.chartRange];
          computeChart.data.datasets[0].data = state.series[state.chartRange];
          computeChart.update();
          return;
        }

        const grad = ctx.createLinearGradient(0, 0, canvas.width || 480, 0);
        grad.addColorStop(0, "rgba(181, 166, 184, 0.55)");
        grad.addColorStop(0.62, "rgba(181, 166, 184, 0.45)");
        grad.addColorStop(1, "rgba(247, 212, 76, 0.65)");

        computeChart = new Chart(ctx, {
          type: "line",
          data: {
            labels: state.labels[state.chartRange],
            datasets: [{
              label: "全网算力 (TFLOPS)",
              data: state.series[state.chartRange],
              borderColor: "#231F20",
              borderWidth: 3,
              backgroundColor: grad,
              fill: true,
              tension: 0.42,
              pointBackgroundColor: "#F7D44C",
              pointBorderColor: "#231F20",
              pointBorderWidth: 2,
              pointRadius: 4,
              pointHoverRadius: 6
            }]
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
              legend: { display: false },
              tooltip: {
                backgroundColor: "#231F20",
                titleColor: "#F7D44C",
                bodyColor: "#FAF5E8",
                padding: 10
              }
            },
            scales: {
              x: {
                grid: { color: "rgba(35,31,32,0.08)" },
                ticks: { color: "#231F20", font: { family: "Space Mono", size: 11 } }
              },
              y: {
                beginAtZero: false,
                grid: { color: "rgba(35,31,32,0.08)" },
                ticks: { color: "#231F20", font: { family: "Space Mono", size: 11 } }
              }
            }
          }
        });
      }

      function initLossChart() {
        const canvas = document.getElementById("lossChart");
        if (!canvas || typeof Chart === "undefined") return;
        if (lossChart) {
          lossChart.resize();
          return;
        }
        const ctx = canvas.getContext("2d");
        lossChart = new Chart(ctx, {
          type: "line",
          data: {
            labels: ["R0-S0", "R0-S32", "R0-S64", "R1-S0", "R1-S32", "R1-S64", "R2-S32", "当前"],
            datasets: [{
              label: "DiLoCo 训练 Loss",
              data: [4.76, 3.85, 3.28, 3.63, 2.94, 2.58, 2.39, 2.24],
              borderColor: "#231F20",
              borderWidth: 3,
              backgroundColor: "rgba(244, 167, 185, 0.35)",
              fill: true,
              tension: 0.35,
              pointBackgroundColor: "#F4A7B9",
              pointBorderColor: "#231F20",
              pointBorderWidth: 2,
              pointRadius: 4
            }]
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
              x: { ticks: { color: "#231F20", font: { family: "Space Mono", size: 11 } } },
              y: { ticks: { color: "#231F20", font: { family: "Space Mono", size: 11 } } }
            }
          }
        });
      }

      function initEmissionChart() {
        const canvas = document.getElementById("emissionChart");
        if (!canvas || typeof Chart === "undefined") return;
        if (emissionChart) {
          emissionChart.resize();
          return;
        }
        const ctx = canvas.getContext("2d");
        emissionChart = new Chart(ctx, {
          type: "line",
          data: {
            labels: ["第1月", "第24月", "第48月", "第84月", "第120月", "第156月", "第181月", "尾部排放"],
            datasets: [{
              label: "日排放量 (YUKI/天)",
              data: [1000, 680, 440, 240, 130, 75, 52, 50],
              borderColor: "#231F20",
              borderWidth: 2.8,
              backgroundColor: "rgba(247, 212, 76, 0.48)",
              fill: true,
              tension: 0.38,
              pointBackgroundColor: "#F7D44C",
              pointBorderColor: "#231F20",
              pointRadius: 4
            }]
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
              x: { ticks: { color: "#231F20", font: { size: 11 } } },
              y: { beginAtZero: true, ticks: { color: "#231F20", font: { family: "Space Mono", size: 11 } } }
            }
          }
        });
      }

      // ================= CALCULATOR =================
      function updateCalculator() {
        const userPower = state.calc.tflops * state.calc.count;
        const dutyCycle = state.calc.hours / 24;
        const effectiveNetwork = Math.max(1, state.networkTflops + userPower);
        const share = (userPower / effectiveNetwork) * dutyCycle;
        const minerPoolDaily = state.calc.dailyEmission * 0.99;
        const dailyYuki = minerPoolDaily * share;
        const monthlyYuki = dailyYuki * 30;

        document.getElementById("calcTflopsOut").textContent = state.calc.tflops.toFixed(1);
        document.getElementById("calcCountOut").textContent = state.calc.count;
        document.getElementById("calcHoursOut").textContent = state.calc.hours;
        document.getElementById("calcDailyYuki").textContent = dailyYuki.toFixed(2);
        document.getElementById("calcMonthlyYuki").textContent = Math.round(monthlyYuki).toLocaleString();
        document.getElementById("calcSharePct").textContent = (share * 100).toFixed(1) + "%";
      }

      // ================= SIMULATION TICK =================
      function startSimulation() {
        if (simTimer) clearInterval(simTimer);
        simTimer = setInterval(() => {
          if (!state.simRunning) return;
          // onlineNodes and networkTflops are derived from real node data — no random drift

          state.series["1H"].shift();
          state.series["1H"].push(state.networkTflops);
          state.series["24H"][state.series["24H"].length - 1] = state.networkTflops;
          state.series["7D"][state.series["7D"].length - 1] = state.networkTflops;

          renderMetrics();
          if (state.view === "console" && state.consoleTab === "overview" && computeChart) {
            computeChart.data.datasets[0].data = state.series[state.chartRange];
            computeChart.update("none");
          }
        }, 3500);
      }

      // ================= EVENTS =================
      document.querySelectorAll("[data-nav]").forEach((el) => {
        el.addEventListener("click", () => switchView(el.dataset.nav));
      });

      document.getElementById("mobileMenuBtn").addEventListener("click", () => {
        document.getElementById("mobileDrawer").classList.toggle("open");
      });

      document.getElementById("heroJoinBtn").addEventListener("click", () => {
        switchView("console");
        document.getElementById("deployModal").classList.add("open");
      });

      document.getElementById("calcDeployBtn").addEventListener("click", () => {
        switchView("console");
        document.getElementById("deployModal").classList.add("open");
      });

      document.querySelectorAll(".sidebar-btn").forEach((btn) => {
        btn.addEventListener("click", () => switchConsoleTab(btn.dataset.ctab));
      });

      document.getElementById("simToggleBtn").addEventListener("click", () => {
        state.simRunning = !state.simRunning;
        const btn = document.getElementById("simToggleBtn");
        btn.classList.toggle("paused", !state.simRunning);
        document.getElementById("simStatusText").textContent = state.simRunning ? "运行中" : "已暂停";
        showToast(state.simRunning ? "实时算力遥测已恢复" : "实时算力遥测已暂停");
      });

      document.getElementById("refreshApiBtn").addEventListener("click", () => {
        syncLiveNetworkAndHead(false);
      });

      document.getElementById("chartRangeTabs").addEventListener("click", (e) => {
        const btn = e.target.closest(".pill-tab");
        if (!btn) return;
        state.chartRange = btn.dataset.range;
        document.querySelectorAll("#chartRangeTabs .pill-tab").forEach((b) => b.classList.toggle("active", b === btn));
        initComputeChart();
      });

      // Toggle node state by clicking a node row
      document.getElementById("myNodeList").addEventListener("click", (e) => {
        const row = e.target.closest(".node-row");
        if (!row) return;
        const id = Number(row.dataset.nodeId);
        const node = state.nodes.find((n) => n.id === id);
        if (!node) return;
        node.status = statusMeta[node.status].next;
        renderNodes();
        showToast(`${node.name} 已切换为「${statusMeta[node.status].text}」`);
      });

      // Explorer controls
      document.getElementById("queryBlockBtn").addEventListener("click", () => {
        fetchBlockByHeight(document.getElementById("blockHeightInput").value);
      });

      document.getElementById("prevBlockBtn").addEventListener("click", () => {
        fetchBlockByHeight(Math.max(0, state.selectedBlock.height - 1));
      });

      document.getElementById("nextBlockBtn").addEventListener("click", () => {
        fetchBlockByHeight(Math.min(state.network.height, state.selectedBlock.height + 1));
      });

      document.getElementById("quickHeightChips").addEventListener("click", (e) => {
        const btn = e.target.closest(".height-chip");
        if (!btn) return;
        fetchBlockByHeight(Number(btn.dataset.height));
      });



      document.getElementById("queryAccountBtn").addEventListener("click", () => {
        lookupAccount(document.getElementById("accountLookupInput").value);
      });

      document.getElementById("queryTxBtn").addEventListener("click", () => {
        lookupTransaction(document.getElementById("txLookupInput").value);
      });

      // Modals
      document.getElementById("walletBtn").addEventListener("click", () => {
        document.getElementById("walletModal").classList.add("open");
      });

      document.getElementById("openApiModalBtn").addEventListener("click", () => {
        document.getElementById("apiBaseInput").value = state.apiBaseUrl;
        document.getElementById("apiModal").classList.add("open");
      });

      document.getElementById("saveApiBtn").addEventListener("click", () => {
        const val = document.getElementById("apiBaseInput").value.trim().replace(/\/+$/, "");
        if (val && !isSafeProxyUrl(val)) {
          showToast("请填写 https:// 开头的 Nginx 反代地址（或 /yuki-api 相对路径）");
          return;
        }
        state.apiBaseUrl = val;
        savePrefs();
        document.getElementById("apiModal").classList.remove("open");
        syncLiveNetworkAndHead(false);
      });

      document.getElementById("resetApiBtn").addEventListener("click", () => {
        state.apiBaseUrl = "";
        state.apiLive = false;
        state.network = { ...SPEC_NETWORK };
        state.headBlock = { ...SPEC_HEAD_BLOCK };
        state.selectedBlock = { ...SPEC_HEAD_BLOCK };
        savePrefs();
        renderChainBar();
        renderBlockExplorer();
        document.getElementById("apiModal").classList.remove("open");
        showToast("已切换回测试网快照模式");
      });

      document.getElementById("openDeployModalBtn").addEventListener("click", () => {
        document.getElementById("deployNodeName").value = "节点 #" + String(state.nodes.length + 1).padStart(2, "0");
        document.getElementById("deployModal").classList.add("open");
      });

      document.querySelectorAll("[data-close]").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.getElementById(btn.dataset.close).classList.remove("open");
        });
      });

      document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
        backdrop.addEventListener("click", (e) => {
          if (e.target === backdrop) backdrop.classList.remove("open");
        });
      });



      document.getElementById("genWalletBtn").addEventListener("click", () => {
        const hexChars = "0123456789abcdef";
        let hex = "";
        for (let i = 0; i < 64; i++) hex += hexChars[Math.floor(Math.random() * 16)];
        document.getElementById("walletAddrInput").value = "yki1" + hex;
        showToast("已生成新的 yki1 + 64位 Hex 测试网地址");
      });

      document.getElementById("confirmWalletBtn").addEventListener("click", () => {
        const hex = normalizeHexAddress(document.getElementById("walletAddrInput").value);
        if (!isValidHexAddress(hex)) {
          showToast("请输入有效的 64 位小写 Hex 地址（可选 yki1 前缀）");
          return;
        }
        state.walletConnected = true;
        state.walletAddress = "yki1" + hex;
        savePrefs();
        renderWalletBtn();
        document.getElementById("accountLookupInput").value = state.walletAddress;
        lookupAccount(state.walletAddress);
        document.getElementById("walletModal").classList.remove("open");
        showToast("钱包已连接：" + formatDisplayAddress(hex, true));
      });

      document.getElementById("confirmDeployBtn").addEventListener("click", () => {
        const name = document.getElementById("deployNodeName").value.trim() || ("节点 #" + String(state.nodes.length + 1).padStart(2, "0"));
        const [gpu, tflopsStr, vram, tps] = document.getElementById("deployGpuSelect").value.split("|");
        const tflops = parseFloat(tflopsStr);
        state.nodes.push({
          id: Date.now(),
          name,
          gpu,
          address: "",
          tflops,
          vram,
          tps,
          status: "training",
          balance: "0.000000000000"
        });
        state.onlineNodes += 1;
        state.networkTflops = Number((state.networkTflops + tflops).toFixed(1));
        renderNodes();
        document.getElementById("deployModal").classList.remove("open");
        showToast(`${name} (${gpu}) 已上线并加入 DiLoCo 训练！`);
      });

      // Jobs & Rewards actions
      document.getElementById("claimJobBtn").addEventListener("click", () => {
        const nextRound = 142 + state.jobs.length - 2;
        state.jobs.unshift({
          id: "JB-0" + nextRound,
          model: "Yuki Genesis 0.2 (316M)",
          progress: `Round ${nextRound} · Step 1/64`,
          vram: "≥ 8GB (AMP)",
          reward: "3.133333333333 tYUKI",
          status: "训练中"
        });
        renderJobs();
        showToast(`已签名接取新任务包 JB-0${nextRound}！`);
      });

      document.getElementById("claimRewardBtn").addEventListener("click", () => {
        const frozenItems = state.rewardsList.filter((r) => r.status === "frozen");
        if (frozenItems.length === 0) {
          showToast("当前窗口所有奖励均已 confirmed 结算完毕！");
          return;
        }
        let added = 0n;
        frozenItems.forEach((r) => {
          r.status = "confirmed";
          added += parseYuki12(r.amount);
          const worker = state.nodes.find((n) => n.address === r.account);
          if (worker) {
            worker.balance = formatYuki12(parseYuki12(worker.balance) + parseYuki12(r.amount), 12);
          }
        });
        renderLedger();
        renderNodes();
        showToast(`已模拟终局确认并结算 +${formatYuki12(added, 12)} tYUKI！`);
      });

      // Calculator controls
      document.getElementById("gpuPresetChips").addEventListener("click", (e) => {
        const btn = e.target.closest(".gpu-chip");
        if (!btn) return;
        document.querySelectorAll("#gpuPresetChips .gpu-chip").forEach((b) => b.classList.toggle("active", b === btn));
        state.calc.tflops = parseFloat(btn.dataset.tflops);
        document.getElementById("calcTflops").value = state.calc.tflops;
        updateCalculator();
      });

      document.getElementById("phaseChips").addEventListener("click", (e) => {
        const btn = e.target.closest(".gpu-chip");
        if (!btn) return;
        document.querySelectorAll("#phaseChips .gpu-chip").forEach((b) => b.classList.toggle("active", b === btn));
        state.calc.dailyEmission = parseFloat(btn.dataset.daily);
        updateCalculator();
      });

      document.getElementById("calcTflops").addEventListener("input", (e) => {
        state.calc.tflops = parseFloat(e.target.value);
        updateCalculator();
      });

      document.getElementById("calcCount").addEventListener("input", (e) => {
        state.calc.count = parseInt(e.target.value, 10);
        updateCalculator();
      });

      document.getElementById("calcHours").addEventListener("input", (e) => {
        state.calc.hours = parseInt(e.target.value, 10);
        updateCalculator();
      });

      // Docs tabs & copy & FAQ
      document.getElementById("docsTabs").addEventListener("click", (e) => {
        const btn = e.target.closest("[data-dtab]");
        if (!btn) return;
        const target = btn.dataset.dtab;
        document.querySelectorAll("#docsTabs [data-dtab]").forEach((b) => {
          b.classList.toggle("btn-cream", b !== btn);
        });
        document.querySelectorAll(".doc-panel").forEach((p) => {
          p.style.display = p.id === "dtab-" + target ? "block" : "none";
        });
      });

      document.querySelectorAll(".copy-btn").forEach((btn) => {
        btn.addEventListener("click", () => copyText(btn.dataset.copy));
      });

      document.querySelectorAll(".faq-q").forEach((btn) => {
        btn.addEventListener("click", () => {
          btn.parentElement.classList.toggle("open");
        });
      });

      // Mascot interactive quips
      document.querySelectorAll(".sticker[data-quip]").forEach((img) => {
        img.addEventListener("click", () => {
          const msg = mascotQuips[img.dataset.quip] || "Yuki 正在努力算力挖矿中！";
          showToast("🐾 Yuki：" + msg);
        });
      });

      // ================= INIT =================
      loadPrefs();
      renderChainBar();
      renderWalletBtn();
      renderNodes();
      renderJobs();
      renderLedger();
      renderBlockExplorer();
      document.getElementById("accountLookupResult").innerHTML = '<div style="color:var(--ink-soft);">输入任意 <code class="font-mono">yki1...</code> 或 64 位小写 Hex 地址并点击查询（配置实时 HTTPS 反代后将请求 <code class="font-mono">GET /account/{addr}</code>）。</div>';
      updateCalculator();
      startSimulation();
      syncLiveNetworkAndHead(true);
      setInterval(() => { if (state.apiLive) syncLiveNetworkAndHead(true); }, 30000);
    })();
  