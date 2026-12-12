#!/usr/bin/env python3
"""Yuki AI Network — issuance and settlement dashboard.

Serves the whitepaper's Section 22 "issuance dashboard" and "contribution
dashboard" pages from the local prototype.  Read-only: no accounts, no chat, no
signing, no chain.  Everything shown is a simulation.

Design constraints for this box (1.2 GiB RAM, shared with other services):
standard library only at runtime, a handful of routes, no template engine, no
background threads doing work.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _source_dir() -> Path:
    """Find the shipped ``src/`` copy (pack.sh) or the repository checkout."""
    candidates = []
    override = os.environ.get("YUKI_SRC")
    if override:
        candidates.append(Path(override))
    candidates.extend((BASE_DIR / "src", BASE_DIR.parents[1] / "src"))
    for candidate in candidates:
        if (candidate / "yuki" / "__init__.py").is_file():
            return candidate
    return candidates[0]


SRC_DIR = _source_dir()
SNAPSHOT = Path(os.environ.get("YUKI_SNAPSHOT", str(BASE_DIR / "snapshot.json")))
sys.path.insert(0, str(SRC_DIR))

HOST = os.environ.get("YUKI_WEB_HOST", "127.0.0.1")
PORT = int(os.environ.get("YUKI_WEB_PORT", "8010"))

TABLE_7_MONTHS = (1, 3, 6, 12, 24, 36, 60, 120, 150, 181)

#: The page uses one inline style block and no script at all, so the dashboard
#: itself can send a strict CSP even if a reverse proxy ever forgets to.
CONTENT_SECURITY_POLICY = (
    "default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
#: Bound request-line/header reads so an idle client cannot pin a worker.
REQUEST_TIMEOUT = 15


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------


def build_live_state() -> dict:
    from yuki import issuance, units
    from yuki.issuance import PoolShares
    from yuki.settlement import (
        ContributionEvent,
        POOL_TRAINING,
        SettlementEngine,
        verify_manifest_digest,
    )

    schedule = []
    for month in TABLE_7_MONTHS:
        daily, monthly, cumulative = issuance.milestone(month).as_row()
        schedule.append(
            {"month": month, "daily": daily, "monthly": monthly, "cumulative": cumulative}
        )

    weights = [500, 300, 200]
    accounts = [bytes([index + 1]) * 32 for index in range(len(weights))]
    engine = SettlementEngine()
    for index, weight in enumerate(weights):
        engine.add_event(
            ContributionEvent(
                event_id=f"day0-w{index}",
                work_unit_id=f"unit-{index}",
                account=accounts[index],
                pool=POOL_TRAINING,
                weight=units.as_decimal(weight),
                evidence_digest=bytes([index + 17]) * 32,
                settlement_day=0,
                accepted_height=1,
            )
        )
    engine.resolve_disputes(0)
    manifest = engine.freeze(
        day=0,
        pool=POOL_TRAINING,
        shares=PoolShares.l0(),
        current_day=8,
        height=100,
        eligible=accounts,
    )

    entries = []
    for index, entry in enumerate(manifest.entries):
        entries.append(
            {
                "account": entry.account.hex()[:16] + "…",
                "weight": units.format_amount(entry.weight, places=0),
                "share": units.format_yuki(entry.weight / manifest.denominator * 100, places=2) + "%",
                "allocation": units.format_amount(entry.allocation),
                "eligible": entry.eligible,
                "proof_ok": manifest.verify_entry(index),
            }
        )

    return {
        "mode": "live",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "network": "yuki-testnet",
        "schedule": schedule,
        "totals": {
            "contribution": units.format_yuki(issuance.total_scheduled_cap(), places=2),
            "genesis": units.format_yuki(issuance.GENESIS_ALLOCATION, places=2),
            "supply": units.format_yuki(issuance.TOTAL_SUPPLY_UPPER_BOUND, places=2),
            "days": str(issuance.SCHEDULE_DAYS),
            "months": str(issuance.SCHEDULE_MONTHS),
        },
        "settlement": {
            "day": manifest.day,
            "pool": manifest.pool,
            "version": manifest.manifest_version,
            "cap": units.format_amount(manifest.cap),
            "gross": units.format_amount(manifest.gross_budget),
            "denominator": units.format_amount(manifest.denominator),
            "user_total": units.format_amount(manifest.user_total),
            "treasury": units.format_amount(manifest.treasury),
            "unissued": units.format_amount(manifest.unissued),
            "root": manifest.leaf_root.hex(),
            "digest": manifest.digest.hex(),
            "digest_ok": verify_manifest_digest(manifest),
            "entries": entries,
        },
    }


def attach_training(state: dict) -> None:
    """Training is precomputed: the host has no numpy and no pip."""
    try:
        if SNAPSHOT.exists():
            snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
            if "training" in snapshot:
                state["training"] = snapshot["training"]
    except Exception:  # noqa: BLE001 - optional panel
        pass


def load_state() -> dict:
    try:
        state = build_live_state()
        attach_training(state)
        return state
    except Exception as exc:  # noqa: BLE001 - dashboard must stay up
        if SNAPSHOT.exists():
            data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
            data["mode"] = "snapshot"
            data["error"] = f"{type(exc).__name__}: {exc}"
            return data
        raise


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------

STYLE = """
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; background: #0b0f14; color: #d7e0ea;
  font: 15px/1.6 -apple-system, "Segoe UI", "Noto Sans SC", sans-serif; }
a { color: #7fb2ff; text-decoration: none; }
a:hover { text-decoration: underline; }
.wrap { max-width: 1080px; margin: 0 auto; padding: 0 20px 64px; }
header { border-bottom: 1px solid #1e2833; margin-bottom: 28px; }
header .wrap { padding-top: 22px; padding-bottom: 18px; display: flex;
  justify-content: space-between; align-items: baseline; gap: 16px; flex-wrap: wrap; }
h1 { font-size: 20px; margin: 0; letter-spacing: .2px; }
.sub { color: #7b8a9b; font-size: 13px; }
.banner { background: #2a1c07; border: 1px solid #5c3d0c; color: #f0c274;
  padding: 10px 14px; border-radius: 8px; font-size: 13px; margin-bottom: 24px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 14px; margin: 18px 0 32px; }
.card { background: #111823; border: 1px solid #1e2833; border-radius: 10px; padding: 14px 16px; }
.card .k { color: #7b8a9b; font-size: 12px; text-transform: uppercase; letter-spacing: .08em; }
.card .v { font-size: 22px; font-variant-numeric: tabular-nums; margin-top: 6px; }
.card .u { color: #7b8a9b; font-size: 12px; }
h2 { font-size: 15px; text-transform: uppercase; letter-spacing: .1em;
  color: #8fa2b8; margin: 34px 0 10px; font-weight: 600; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid #1a232e; font-size: 13.5px; }
th { color: #7b8a9b; font-weight: 500; font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }
td.num, th.num { text-align: right; }
tr:last-child td { border-bottom: none; }
code, .mono { font-family: ui-monospace, "Cascadia Mono", Consolas, monospace; font-size: 12.5px; }
.mono { color: #9fb0c3; word-break: break-all; }
.ok { color: #5fd08a; }
.bad { color: #ff7a7a; }
ul.pages { list-style: none; padding: 0; margin: 0; }
ul.pages li { padding: 9px 0; border-bottom: 1px solid #1a232e; display: flex;
  justify-content: space-between; gap: 12px; font-size: 13.5px; }
ul.pages li:last-child { border-bottom: none; }
.tag { font-size: 11px; padding: 2px 8px; border-radius: 999px; white-space: nowrap; }
.tag.on { background: #10301f; color: #5fd08a; border: 1px solid #1c5236; }
.tag.off { background: #2a1518; color: #ff8f8f; border: 1px solid #5c2027; }
footer { margin-top: 44px; padding-top: 18px; border-top: 1px solid #1e2833;
  color: #66788c; font-size: 12.5px; }
footer p { margin: 6px 0; }
"""


def esc(value: object) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _as_int(value: object, default: int = 0) -> int:
    """Best-effort integer from snapshot JSON; the page must never crash on it."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _as_float(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


TRAINING_TEMPLATE = """
<h2>训练监控（本地实测）</h2>
<p class="sub">真实梯度下降：词表 32 / 上下文 4 / 隐层 24 的 softmax 语言模型，两个 worker 各训练 {steps} 步、共 {tokens} 个有效 token，
权重经 FedAvg 平均。此面板由本地跑出的结果写入快照，服务器只做只读展示。</p>
<table>
  <thead><tr><th class=num>Worker</th><th class=num>步数</th><th class=num>有效 token</th><th class=num>训练 loss</th><th class=num>验证 loss</th></tr></thead>
  <tbody>{rows}</tbody>
</table>
<p class="sub">平均后验证 loss：<strong>{averaged:.3f}</strong> · 权重校验：{verified} · 配置摘要：<span class="mono">{config_digest}</span></p>
<p class="sub">验证会从提交的权重重算验证集 loss，能发现截断、损坏与虚报；它<strong>不能</strong>证明训练数据是分配的那一份。</p>
"""


def training_html(training: dict) -> str:
    """Render the optional training panel from snapshot JSON, fully escaped."""
    if not isinstance(training, dict):
        return ""
    workers = training.get("workers")
    if not isinstance(workers, list) or not workers or not isinstance(workers[0], dict):
        return ""
    rows = "".join(
        "<tr><td class=num>{}</td><td class=num>{}</td><td class=num>{}</td>"
        "<td class=num>{:.3f} &rarr; {:.3f}</td><td class=num>{:.3f}</td></tr>".format(
            esc(worker.get("worker", "")),
            _as_int(worker.get("steps")),
            _as_int(worker.get("tokens")),
            _as_float(worker.get("first_loss")),
            _as_float(worker.get("last_loss")),
            _as_float(worker.get("val_loss")),
        )
        for worker in workers
        if isinstance(worker, dict)
    )
    return TRAINING_TEMPLATE.format(
        steps=esc(_as_int(workers[0].get("steps"))),
        tokens=esc(_as_int(training.get("total_tokens"))),
        rows=rows,
        averaged=_as_float(training.get("averaged_val_loss")),
        verified="<span class=ok>通过</span>" if training.get("verified") else "<span class=bad>失败</span>",
        config_digest=esc(str(workers[0].get("config_digest", ""))[:32]) + "...",
    )


def render(state: dict) -> str:
    totals = state["totals"]
    settlement = state["settlement"]
    mode = state["mode"]
    mode_note = (
        "实时计算（服务器本地运行原型）"
        if mode == "live"
        else "静态快照（服务器未能实时计算，见页面底部错误）"
    )

    schedule_rows = "\n".join(
        "<tr><td class=num>{}</td><td class=num>{}</td>"
        "<td class=num>{}</td><td class=num>{}</td></tr>".format(
            esc(row.get("month", "")),
            esc(row.get("daily", "")),
            esc(row.get("monthly", "")),
            esc(row.get("cumulative", "")),
        )
        for row in state["schedule"]
        if isinstance(row, dict)
    )

    entry_rows = "\n".join(
        "<tr><td class=mono>{}</td><td class=num>{}</td><td class=num>{}</td>"
        "<td class=num>{}</td><td class=num>{}</td></tr>".format(
            esc(entry.get("account", "")),
            esc(entry.get("weight", "")),
            esc(entry.get("share", "")),
            esc(entry.get("allocation", "")),
            "<span class=ok>通过</span>" if entry.get("proof_ok") else "<span class=bad>失败</span>",
        )
        for entry in settlement["entries"]
        if isinstance(entry, dict)
    )

    error_block = ""
    if state.get("error"):
        error_block = f"<p class=sub>实时计算失败：<code>{esc(state['error'])}</code></p>"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Yuki AI Network — 发行与结算看板（模拟）</title>
<style>{STYLE}</style>
</head>
<body>
<header><div class="wrap">
  <div>
    <h1>Yuki AI Network · 发行与结算看板</h1>
    <div class="sub">Whitepaper v0.7 · 本地原型 · {esc(mode_note)}</div>
  </div>
  <div class="sub">更新于 {esc(state["generated_at"])} UTC</div>
</div></header>

<main class="wrap">
  <div class="banner">
    <strong>模拟环境。</strong>这里是白皮书 v0.7 的单进程原型输出，不是公网测试网、没有共识、没有链上结算、没有训练网络。
    页面上的 YUKI 全部是模拟数字，<strong>没有任何价值</strong>，也不构成任何投资、兑换或收益承诺。
  </div>

  <div class="grid">
    <div class="card"><div class="k">发行排期</div><div class="v">{esc(totals["months"])} 个月</div><div class="u">{esc(totals["days"])} 个结算日</div></div>
    <div class="card"><div class="k">贡献发行上限</div><div class="v">{esc(totals["contribution"])}</div><div class="u">YUKI（含 1% 协议费）</div></div>
    <div class="card"><div class="k">创世分配</div><div class="v">{esc(totals["genesis"])}</div><div class="u">YUKI（单独记账）</div></div>
    <div class="card"><div class="k">参考总供给上限</div><div class="v">{esc(totals["supply"])}</div><div class="u">无燃烧假设下的理论值</div></div>
  </div>

  <h2>发行日程（Table 7）</h2>
  <table>
    <thead><tr><th class=num>协议月</th><th class=num>日上限</th><th class=num>月上限</th><th class=num>累计上限</th></tr></thead>
    <tbody>{schedule_rows}</tbody>
  </table>

  <h2>第 {esc(settlement["day"])} 日结算清单（{esc(settlement["pool"])} 池 · v{esc(settlement["version"])}）</h2>
  <div class="grid">
    <div class="card"><div class="k">当日毛预算</div><div class="v">{esc(settlement["gross"])}</div><div class="u">上限 {esc(settlement["cap"])}</div></div>
    <div class="card"><div class="k">冻结分母</div><div class="v">{esc(settlement["denominator"])}</div><div class="u">有效权重合计</div></div>
    <div class="card"><div class="k">用户合计</div><div class="v">{esc(settlement["user_total"])}</div><div class="u">12 位小数</div></div>
    <div class="card"><div class="k">国库发行</div><div class="v">{esc(settlement["treasury"])}</div><div class="u">未发行 {esc(settlement["unissued"])}</div></div>
  </div>

  <table>
    <thead><tr><th>账户</th><th class=num>权重</th><th class=num>占比</th><th class=num>分配</th><th class=num>Merkle 证明</th></tr></thead>
    <tbody>{entry_rows}</tbody>
  </table>

  <p class="sub">清单摘要 SHA-256：<span class="mono">{esc(settlement["digest"])}</span><br>
  叶子根：<span class="mono">{esc(settlement["root"])}</span><br>
  摘要可重算：{"<span class=ok>是</span>" if settlement["digest_ok"] else "<span class=bad>否</span>"}
  · 证明只证明「包含于该根」，不证明训练真实发生或分配公平。</p>

  {training_html(state["training"]) if isinstance(state.get("training"), dict) else ""}

  <h2>站点页面状态（§22）</h2>
  <ul class="pages">
    <li><span>发行看板 · 上限、分母、用户/国库、未发行</span><span class="tag on">已开放（模拟）</span></li>
    <li><span>贡献看板 · 工作单元、验收、冻结奖励</span><span class="tag on">已开放（模拟）</span></li>
    <li><span>训练监控 · 基础模型版本、完整单元、评测</span><span class="tag on">已开放（本地实测）</span></li>
    <li><span>模型仓库 · 模型卡、许可证、权重</span><span class="tag off">未实现</span></li>
    <li><span>容量进度 · C_d 与四道闸门</span><span class="tag off">未实现</span></li>
    <li><span>Yuki Chat · 推理服务</span><span class="tag off">L0 关闭</span></li>
  </ul>

  <footer>
    <p>实现范围与已知差距见仓库 <code>IMPLEMENTATION.md</code>；本页面只读，不接受输入、不上传数据、不保存会话。</p>
    <p>测试 YUKI 无价值。本页面不构成投资要约、固定回报、上市或回购承诺。</p>
    {error_block}
  </footer>
</main>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# http
# ---------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    server_version = "yuki-web/0.1"
    sys_version = ""
    # Bound the request line and headers; an idle client must not pin a worker
    # until the process runs out of bounded handler slots.
    timeout = REQUEST_TIMEOUT

    def _send(self, code: int, body: bytes, content_type: str, *, cache: str = "no-store") -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        path = self.path.split("?", 1)[0]
        try:
            if path in ("/", "/index.html"):
                body = render(self.server.state).encode("utf-8")  # type: ignore[attr-defined]
                self._send(200, body, "text/html; charset=utf-8")
            elif path == "/api/state":
                # allow_nan=False keeps the JSON valid even if a hand-edited
                # snapshot carried NaN/Infinity; the outer handler fails closed.
                body = json.dumps(
                    self.server.state,  # type: ignore[attr-defined]
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                ).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
            elif path == "/healthz":
                self._send(200, b"ok\n", "text/plain; charset=utf-8")
            else:
                self._send(404, b"not found\n", "text/plain; charset=utf-8")
        except Exception as exc:  # noqa: BLE001 - never leak internals
            sys.stderr.write(f"dashboard request failed: {type(exc).__name__}: {exc}\n")
            self._send(500, b"internal dashboard error\n", "text/plain; charset=utf-8")

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def configure_server(server):
    """Apply the shared bounded-transport limits to an already bound server.

    The helper is stdlib-only and shipped as ``src/yuki/http_limits.py``; the
    import is local so a snapshot-only dashboard still starts when the src copy
    is present but the full prototype dependencies are not.
    """
    from yuki.http_limits import limit_http_server
    return limit_http_server(server)


def main() -> int:
    started = time.time()
    try:
        state = load_state()
    except Exception as exc:  # noqa: BLE001
        print(f"fatal: could not build state: {exc}", file=sys.stderr)
        return 1
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    server.state = state  # type: ignore[attr-defined]
    try:
        configure_server(server)
    except ImportError as exc:
        print(f"fatal: bounded HTTP transport unavailable: {exc}", file=sys.stderr)
        server.server_close()
        return 1
    print(
        f"yuki-web listening on http://{HOST}:{PORT} "
        f"(mode={state['mode']}, built in {time.time() - started:.2f}s)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
