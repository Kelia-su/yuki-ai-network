# Yuki AI Network 主网上线路线清单

> 更新时间：2026-12-18

---

## 一、共识层（最高优先级）

- [x] 修复 BFT 活性问题：换轮重置超时计时器、大轮次跳跃不卡死（`46219f4`）
- [x] 合并 `_vote_journal` 与 `_store` 为单一 SQLite 文件，消除双库分裂（`46219f4`）
- [x] 崩溃恢复测试：在任意高度 kill -9 节点，重启后状态必须能恢复且不产生分叉（`4c70df4`）
- [x] 拜占庭测试：3/4/7 节点配置下，模拟 1 个节点作恶或静默，验证活性与安全性（`4c70df4`）
- [x] 移除 `manual_clock`：主网不能手动推进时钟，改用真实时间驱动的窗口调度（`15422f8`）
- [x] 去掉 `producer` 单点：v5 块 + coordinator proposer + CommitCertificate，三节点（VPS/101/154）真实 vote 签名接线完成，每轮 v5-quorum votes=3（`1f7984e`…`777159c`）
- [x] p2p 层真实网络压测：丢包/分区/延迟场景框架（`acf125a`；跨地域实测待主网前）

---

## 二、结算与经济（钱必须算对）

- [x] `sealed_windows` 全部查询加 `pool` + `status='sealed'` 过滤（`6d6cff7`）
- [x] `ExecutionLedger` 的 audit/surcharge 发放路径补全（`46219f4`）
- [x] `spot_check_rate` 强制最小值 1e-3，NULL 不允许绕过（`46219f4`）
- [x] `founder_rate` 定版：0.1% 从 1% 协议费中扣（`5f8debe`）；地址定值待用户
- [x] 代数测试：对每个 settlement window，断言 Σ payouts = cap；多 pool、多 worker、surcharge 场景全覆盖（`4463cec`）
- [x] 双花与重放测试：同 nonce、过期交易、跨 chain_id 签名全部被拒（`4463cec`）
- [x] issuance schedule 审计完成（`29ea603`，docs/issuance-audit.md）；DISCREPANCY 核查完毕：D-1 已修（`4e55eef`），D-2/D-3 归并为一项白皮书脚注待办，D-4 关闭

---

## 三、存储与数据完整性

- [x] node_store.py 迁移去 `executescript()`，迁移在事务内可回滚（`46219f4`）
- [x] `tasks.base_digest` 统一 TEXT 存储（`46219f4`）
- [x] 快照与状态导出（app_snapshots）的恢复演练（`3f15d05`）
- [x] DB 备份策略：脚本就绪，VPS systemd timer `yuki-backup.timer` 每日 02:00 CST 执行，保留最近 7 份（`80ba239` 配置落地）

---

## 四、安全

- [x] 矿工/worker 凭据全部走环境变量或 vault，零硬编码（`b55ed80`）
- [x] SSH 部署改用 host key 校验，弃用 `AutoAddPolicy`（`78b305b`）
- [x] RPC 端点审计 + LAN token 鉴权（`e35506e`，docs/rpc-endpoints.md）
- [x] 钱包恢复码不留命令行历史（`--code` 改为 getpass 交互输入）（`46219f4`）
- [x] CSP 中期把内联 JS 拆成外部文件，策略收紧为 `'self'`（`78b305b`）
- [x] 依赖供应链审计：constraints + docs/dependency-audit.md + chart.js SRI（`0baa56a` 批次内）
- [x] 审计路径对抗性测试（`29ea603` tests/test_audit_adversarial.py）

---

## 五、运维与工程化

- [x] VPS 临时脚本整合为 scripts/testnet_admin.py（`3f15d05`）；服务器端 33 个调试脚本已清除
- [x] 出块与窗口 seal 自动化基础：genesis_utc UTC 时钟 + auto_block_interval（`15422f8`）
- [x] 节点监控脚本 monitor_node.py（`6c76cdf`）；告警接入待部署
- [x] 结构化日志指南 + start_miner PYTHONUTF8 默认（`6c76cdf`）
- [x] GPU 矿池：超时 SIGTERM → SIGKILL 升级、result.pt 结果文件自动清理（`46219f4`）
- [x] `text_dispatch` 与 GPU 矿池两套 work 路径统一或明确边界：PoolService v1 死代码（pool.py / pool_http.py / scripts/pipeline_demo.py / scripts/pool_http.py / tests/test_pool.py）已删除；活跃路径唯一为 text_dispatch + text_work

---

## 六、产品与文档

- [x] dashboard KPI 实时化 + rewards 动态刷新（`08774ef`）
- [x] 前端交易查询支持输入校验与完整错误态展示：explorer.js 已有高度非负整数校验、地址 64-hex/yki1 前缀校验、404 与 API 错误双语文案、Enter 提交（`08774ef` 批次内）
- [x] 白皮书版本定稿（v0.8 → v0.9）：Table 6 founder/treasury 拆分脚注、DiLoCo/审计最终参数节、测试网专用 flag 标注全部补完（`4763a06` 批次）
- [x] README 双语 + 节点运维/矿工接入章节（`08774ef`）
- [x] 公开区块浏览器独立页 site/explorer.html（`08774ef`）

---

## 七、主网前的最终门禁

- [x] 全量测试套件 CI 绿灯：pyflakes 80 warnings 全部清零，GitHub Actions `pytest` + `package` 两个 job 通过（`4763a06`）
- [ ] 一周以上无人值守 soak test：自动出块、自动结算、矿工持续提交，无人工干预（已于 2026-12-18 21:54 CST 启动，起始高度 270，三 validator 全程 v5-quorum）
- [ ] 安全审计（内部或第三方）出具报告，全部高危项关闭
- [ ] 创世配置冻结：chain_id、issuance 参数、founder/treasury 地址、初始 validator 集合定版

---

## 优先级说明

**共识层没过关之前，后面的一切都无意义。** 分叉或卡死的链，结算再正确也守不住。建议按以下顺序推进：

1. 共识稳定性（第一节全部完成）
2. 结算正确性（第二节代数测试通过）
3. 工程自动化（第五节，消除手动依赖）
4. 安全审计（第四节 + 第七节门禁）
5. 产品完善（第六节）
