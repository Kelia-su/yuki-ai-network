# Yuki 部署池设计：从模型推理到可复核结算

**状态：设计提案，未激活。** 第一版只做隔离环境中的 Yuki 模型推理和零发行影子账。目标是回答三个问题：哪台合格设备接了哪次请求，什么证据说明它按约交付，账本为什么最多认可一次。注册、在线、下载权重或自报算力本身都不是贡献。本文不改变发行曲线、池份额、费率、资格、申诉期或现有节点配置。

## 1. 现状与边界

| 层次 | 可核对的依据 | 工程结论 |
| --- | --- | --- |
| 规范 | [白皮书 v0.9](whitepaper-v0.9-en.md) 延续 [v0.7](whitepaper-v0.7-en.md) 第 7 至 15 节；见第 14.2、16A 节及新版结算说明 | L0 只奖励训练。推理奖励须单独获批；统一工作池内有两类工作，不新增独立发行池。一次推理由一个服务节点执行，复验不算第二次服务。公开聊天与奖励激活是两道独立的门。 |
| 发行 | [issuance.py](../src/yuki/issuance.py) 的 `PoolShares`、[发行审计](issuance-audit.md) | `l0()` 为训练 1、部署 0；`post_deployment()` 构造 0.85 / 0.15，不是启用开关。第 16A 节描述的是按历史观测在期前冻结的动态方案，不能把静态构造器当成已运行的调节器，也不在此选择参数。 |
| 持久化 | [node_store.py](../src/yuki/node_store.py) 的版本 10 迁移、[池结算测试](../tests/test_pool_settlement.py) | 账本池名为 `training` 和 `deployment`，旧名 `inference` 不能用于封账。表中能存池名，不等于已有推理收据入口。 |
| 结算 | [native_node.py](../src/yuki/native_node.py) 的 `seal_training_window`、[settlement.py](../src/yuki/settlement.py) 的 `SettlementEngine.freeze`、[后续工作记录](next-steps-2026-12.md) | 节点接受两种池名，但封账传入 `PoolShares.l0()`；空池封账会拒绝，有事件也不能从零份额得到部署奖励。引擎能按传入的份额计算清单，不代表原生节点已经支持双池付费。 |
| 协议 | [文本协议](../src/yuki/text_protocol.py)、[副本协议](../src/yuki/replica_protocol.py)、[副本分配说明](replica-assignment-protocol.md) | 可借鉴指派绑定、结果签名、独立复验。训练检查点承诺和参数增量比较不能证明文本推理正确或用户收到了响应。 |

下文除明确标为“现有”的入口和规则外，字段、状态、接口、阈值和上线步骤均为建议，不表示已经部署。

## 2. 今天可运行的最小闭环

在仓库根目录用 PowerShell 执行，前提是当前 Python 已安装项目依赖和 CPU 可用的 PyTorch，且本地有完整的[研究检查点](../release/yuki-genesis-0.1-research/model.pt)和[发布清单](../release/yuki-genesis-0.1-research/manifest.json)。只使用可信发布包；同包校验和只能检查一致性。[模型卡](../release/yuki-genesis-0.1-research/MODEL_CARD.md)明确它是字节级研究模型，上下文为 64 字节，不能当作聊天产品。生成入口见 [text_lm.py](../src/yuki/text_lm.py) 和[文本模型说明](text-lm.md)。

下面用一个内存字典模拟注册表，以本地函数返回模拟交付，第二次 CPU 生成模拟复验。只有生成、事件去重、清单冻结和证明检查调用现有实现。测试账号、请求、收据和权重仅为隔离夹具，不接节点、不发交易，不把探针写进实际贡献分母。

```powershell
@'
import json, sys
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
sys.path.insert(0, 'src')
from yuki import canonical, settlement, text_lm
from yuki.issuance import PoolShares

release = Path('release/yuki-genesis-0.1-research')
model = json.loads((release / 'manifest.json').read_text(encoding='utf-8'))
checkpoint = release / 'model.pt'
digest = text_lm.checkpoint_sha256(checkpoint)
assert digest == model['checkpoint']['sha256']
registry = {'cpu-local': (digest, bytes.fromhex('11' * 32), 1)}
request = dict(request_id='fixture-1', model=digest, prompt='Yuki', limit=8)
node = next(name for name, (version, account, free) in registry.items()
			if version == request['model'] and free > 0)

def serve():
	return text_lm.generate_from_checkpoint(checkpoint, request['prompt'],
		max_new_tokens=request['limit'], temperature=0.0, seed=7, device='cpu')

reply = serve()
assert reply == serve() and not reply['truncated_prompt']
assert reply['generated_bytes'] == request['limit']
receipt = dict(request_id=request['request_id'], node=node, model=digest,
			   delivered=reply['generated_bytes'], text=reply['text'])
evidence = sha256(canonical.canonical_json(receipt)).digest()
engine = settlement.SettlementEngine()
worker = registry[node][1]
work = dict(work_unit_id='fixture/deployment/fixture-1', account=worker,
			pool='deployment', weight=Decimal(receipt['delivered']),
			evidence_digest=evidence, settlement_day=0, accepted_height=1)
engine.add_event(settlement.ContributionEvent(event_id='first', **work))
try:
	engine.add_event(settlement.ContributionEvent(event_id='retry', **work))
except settlement.DuplicateWorkUnit:
	pass
else:
	raise AssertionError('duplicate work accepted')
engine.resolve_disputes(0)
batch = engine.freeze(day=0, pool='deployment', shares=PoolShares.l0(),
	current_day=1 + settlement.APPEAL_WINDOW_DAYS, height=2, eligible=[worker])
assert len(batch.entries) == 1 and batch.denominator == 8
assert batch.gross_budget == batch.actual_issuance == 0
assert settlement.verify_manifest_digest(batch) and batch.verify_entry(0)
print('PASS: 1 work, 8 bytes, duplicate rejected, 0 YUKI')
'@ | python -B -
```

预期只需看到末行 `PASS: 1 work, 8 bytes, duplicate rejected, 0 YUKI`。这里直接推进的是引擎的测试日，不是改变节点时钟。`generate_from_checkpoint` 对非法 UTF-8 使用替换字符，返回 `text` 和 `generated_bytes`，不返回原始生成序列。故此例只能验证同环境返回值与记账约束，不能从文本重新编码证明 token 一致，也没有测试网络、签名或持久化。

## 3. 资源注册与请求路由（建议）

第一版由一个可追责的协调者维护注册表、配额和租约，网关负责接入、交付计量和签收，受控社区节点只做推理，独立验证端复算，账本只读已裁决事件。控制面不托管模型；运营方验证设备不算社区容量、不领服务奖励。[训练派发器](../src/yuki/text_dispatch.py)和 [GPU 作业池](../scripts/gpu_worker_pool.py)处理训练工作，不能用作在线推理可用性的证明。

1. **发布服务规格**。发布方审核模型许可与用途，冻结 `profile_digest`：模型文件及配置摘要、分词器及版本、精度和量化、后端版本、上下文、输出上限、停止条件、解码策略、基准负载与延迟目标。试验只开一个规格、贪心解码、单请求非流式；超上下文直接拒绝，禁止静默截断、换模型或降精度。训练节点须主动选择加入，不能自动转入。
2. **注册与实测**。账号签署 `node_id, operator_id, key_version, device_slot, profile_digest, region, processor_policy, memory_limit, concurrency_limit`。审核处理方和地域后，网关以合成请求检查加载摘要、已知输出、首 token 延迟、持续吞吐、峰值显存与并发；公布基准版本。自报设备仅作提示。注册状态 `pending → probing → ready → draining/offline`；复验失败或撤权进入 `quarantined`，重新审核才能恢复。
3. **租约而非在线标记**。节点主动建立双向认证通道；试验每 10 秒带递增序号报告在途数、空闲槽和 KV 缓存余量，30 秒无新心跳则停止派单。协调者以自身时钟和已占槽位为准，旧心跳不得恢复过期租约。同一设备的训练和推理共用容量台账，训练已占资源不可再预留。换版本先排空再探测。
4. **准入和选择**。先检查调用方权限、限流、用途、模型及地区，再过滤租约、实测并发、上下文和显存。按网关观测的 `预计排队时间 + 同长度档预填充耗时 + 输出上限 / 保守解码速率` 升序，平局按请求与节点标识的稳定摘要排序。预测超时或队列满则拒绝；无合格节点返回 `503`，配额不足返回 `429`。不回退到未审核节点或控制面 CPU。
5. **派单**。同一数据库事务登记幂等键、预留配额和成本、条件占槽、写租约及待发送指派。事务提交后发送；占槽冲突重选，失败整笔回滚。节点先持久化指派键再执行。一次只有一份有效服务租约，不并发竞速；验证用另一身份、另一执行号，不能接收服务份额。

## 4. 请求、收据与验证（建议）

下表是逻辑记录，不是已发布的 HTTP 路径。沿用 [canonical.py](../src/yuki/canonical.py) 的 `canonical_json` 和 `tagged` 思路；为指派、执行、交付、裁决分别定义 `yuki-deployment/<类型>/v1` 签名域。签名覆盖除签名本身外的全部字段，包括 `version, chain_id, network, signer, key_version, issued_at_ms, expires_at_ms`。摘要用 32 字节、传输用小写十六进制；计数和毫秒为非负整数，拒绝重复键、浮点、超限及未知版本。验签还须检查当时授权、撤销状态和绑定关系。

| 记录及责任方 | 最小字段 | 可信边界 |
| --- | --- | --- |
| 请求，网关认证后建立 | `request_id, caller_ref, idempotency_key, purpose, profile_digest, input_commit, input_count, max_output, decode_digest, deadline_ms, policy_version` | `request_id` 由网关随机生成。`purpose` 由准入策略决定，区分真实服务、探针和复验。正文走短期私有通道，网关用冻结分词器计数。 |
| 指派，协调者签名 | `request_digest, request_id, attempt_id, generation, node_id, beneficiary, profile_digest, lease_until_ms, reservation_id, epoch, window_id, rules_digest` | 指派摘要绑定受益账户、冻结规则及本次租约。结算归属在首次准入确定，截止时间不得越过该窗口接单边界；重试不换期。 |
| 执行收据，节点签名 | `assignment_digest, attempt_id, generation, loaded_model_digest, backend_digest, output_commit, produced_count, finish_reason, started_ms, ended_ms` | 实际 token ID 序列与收据分通道返回；节点声明的耗时、产量、成功标志不能单独计奖。 |
| 交付收据，网关签名 | `request_id, assignment_digest, execution_digest, output_commit, delivered_count, delivery_status, ack_digest, delivered_at_ms` | 网关复核输出序列、分词器、上限和终止原因；客户端通过认证会话确认请求、响应摘要及完整长度。只有与网关发送记录相符的完整确认才算交付，写入套接字不算。 |
| 裁决，验证端签名 | `request_id, execution_digest, delivery_digest, profile_digest, replay_commit, verdict, reason_code, evidence_version, decided_height` | 保存复算版本与结论；证据摘要绑定完整签名链，单独的摘要或包含证明不证明推理正确。 |

**先复验再交付。** 试验版只接收合成数据；服务模型适配器需暴露原始 token ID，而非仅返回渲染文本。先校验租约、模型和执行收据，再由不同操作者的受控验证端在同规格下全量重放，逐项核对输入处理、原始输出 ID、停止位置和计数。通过才允许网关发送；收到确认后验证端绑定交付收据形成最终裁决。超时、异构后端分歧、证据缺失或签名冲突均隔离待查，不以多数相似文本放行，不自动判罚。重放证明符合指定执行规则，不证明答案正确、需求真实或节点独占算力。

## 5. 故障、重试与防重复（建议）

正常路径为 `reserved → leased → verified → awaiting_ack → delivered → accepted → frozen → pending → confirmed`；影子模式止于影子清单。`accepted` 只承认贡献。取消、失败、过期、隔离都有原因码和状态版本，更新时比较旧状态与 `generation`，终态不可被迟到消息覆盖。

| 场景 | 唯一动作及恢复办法 |
| --- | --- |
| 并发重发或响应丢失 | 对 `(network, caller_ref, idempotency_key)` 建唯一约束，比较覆盖正文与参数的私有请求指纹。相同返回原状态或未过期结果，不再占槽；不同返回 `409`。结果已删返回 `410`，不得触发隐式重算。 |
| 指派发送后崩溃 | 按事务内待发送记录补发原指派；节点以 `(request_id, generation)` 去重，同代不同摘要拒绝。重启扫描未完成租约并与节点对账，先恢复占用再接新单。 |
| 节点失联、超时或显存不足 | 先撤销旧代交付权限，确认旧执行已停止或由执行端强制截止。仅在尚未开始交付、剩余时限和成本允许时，换节点递增代次重派一次。无法确认停机则隔离占用，不释放后再花；旧代结果只留故障记录。 |
| 取消、断线或确认丢失 | 首次发送前持久化唯一胜出代次及响应承诺。开始交付后禁止换节点重算，断线凭原请求查询或重取同一结果，重复确认只处理一次。取消时按已确认交付结算用量；首版无部分交付奖励。确认超时转待核，无法举证则无奖励。 |
| 裁决或写账重放 | 在一个事务内锁定最终裁决、结清预留并写唯一工作和待入账事件。消费端按工作键去重，同键同摘要返回原记录，异摘要暂停对账。封账重试读取既有清单，不新建版本绕过冲突。执行结果不明先查原指令，禁止换标识补发。 |

**重复工作与虚假需求分开处理。** `work_unit_id = SHA256(tagged(部署工作域, canonical_json({chain_id, network, request_id})))`，不含节点、尝试号、窗口和清单版本；所有窗口共享唯一索引，最多一个受益人。不同合法请求可有相同文本，不按文本哈希去重。网关限制账号和全局速率，排除节点自请求、关联控制方互刷、探针、填充及验证副本；异常集中度和重复模式进入人工复核，设备指纹不是身份凭证。服务流量与合成流量使用不同凭据和账库。

## 6. 数据最小化（建议）

普通 GPU 执行期间，服务节点和复验端都可能看到明文。传输加密不能消除该风险。真实请求前须披露接收方、地域、复验用途和删除期限，取得同意并签订处理协议；试点禁止敏感数据。拒绝复验授权时不派单，不把对话转作训练语料。

- 仅向当前租约和授权验证端发放一次性读取权；输入输出分别以每请求独立随机秘密盐和域分离摘要承诺，盐与原文不入公开账。用于幂等比较的指纹由网关用独立密钥计算，避免短提示词被公开摘要反查。
- 默认不落盘正文，完成复验和交付后清理临时缓冲、KV 缓存及读取权；重取只用限时加密缓存。禁写访问日志正文、崩溃转储、鉴权头和逐请求监控标签。删除任务记录结果；超过保存上限即删，不因重试续期。
- 受限审计库存放签名记录、策略快照、裁决和去重标记，至少覆盖申诉与执行对账；公开层只给聚合量和批次承诺。原文删除后只能核对签名和计量，不能声称可重放。若争议必须依赖已删材料且无法裁定，暂停该批结算；保留与申诉方案未获批前只跑合成数据。

## 7. 预算与账本接入

### 7.1 三本账不能互相抵扣（建议）

| 账 | 接单前 | 完成或失败后 |
| --- | --- | --- |
| 用户免费配额 | 按账号、模型、周期原子预留 `input_count + max_output`，另检全局队列、并发、上下文及每日输出硬上限 | 成功按可信输入和实际交付输出销账，退差额；取消只计实际交付，服务端失败不扣配额。释放前先阻止旧租约继续执行。配额不转让、不滚存、不兑换。 |
| 运营资金 | 按实测预填充、解码、显存占用、带宽、复验及允许重试估算最坏成本；已承诺未使用成本、在途预留、新请求和安全储备之和不得超过已落实资金 | 逐次记录真实成本，含失败和复验；用户免扣不等于运营零成本。余额不足停止接单，不能用预计发行或销毁额补现金。 |
| 贡献与发行 | 期前冻结 `rules_digest`，覆盖模型桶、计量、资格、费率、池份额、上限、取整及申诉规则。L0 部署预算始终为零 | 影子统计不进正式账，不补发。将来仅计真实需求中通过验证且网关确认交付的有效输出 token；输入、未交付部分、重试副本、待机、探针和复验均为零权重。 |

例如一次成功调用有 12 个输入、最多 32 个输出，实际交付 20 个有效输出：预留 44，销账 32，释放 12。未来若获批，候选部署权重为 20，不是 32 或 44；今天 L0 的部署发行仍为 0。不同模型或量化档不得直接相加，未公布分桶预算前只接一种规格。

### 7.2 从收据到清单（建议）

1. **事件**。只接收完整签名链和 `pass` 裁决，且须符合准入、交付和用途规则。将裁决记录 ID、稳定工作键、受益账户的 32 字节地址、`deployment`、有效输出整数转 `Decimal`、证据包的 32 字节摘要、归属期和接受高度分别映射到 `ContributionEvent`。冻结前纠错以 `correction_of` 追加，保留原件；只取最终版本。禁止客户端指定权重或自行标记通过。
2. **原生节点接入阻断项**。现有 `seal_training_window` 要求 `task_kind == training`、`status == audited` 且 `audit_mode` 为 `replayed` 或 `replicated`。须增加独立部署任务和裁决的持久化、校验及回滚路径，不伪造训练步数或沿用训练审计标签。`SettlementEngine` 在单实例内按 `(day, pool)` 冻结，不能把进程内去重当成跨窗口保障。
3. **预留一次**。现有 `_window_budget` 限制窗口上限，`_day_reserved` 累加未回滚的封账行 `cap` 并考虑旧奖励。若同一窗口两池各写一次完整上限，会重复占用。建议以 `(chain_id, day, window_id)` 锁定一笔父预算，子清单按池唯一，原子核对所有父预算加未覆盖的旧占用不超 `issuance.cap_for_day(day)`，同时保留实际支出的保守检查。不能只替换 `l0()` 调用。影子账与原生预算完全隔离。
4. **冻结**。白皮书以 100 块为一结算期，服务 UTC 日不是结算时钟。按第 14.1 节和引擎检查，至少到 `day + 1 + APPEAL_WINDOW_DAYS`，整期争议已解决且无有关待决挑战才能冻结。建议按期、池和唯一规格复算分母，窗口只做接单和预留分片；现有节点按窗口封账，两种口径须先完成协议裁定和迁移验证。迟到不得改分母或移到下一期套利。
5. **执行**。保存有序事件快照、规则摘要、资格快照、清单版本、叶根和清单摘要。建议采用批量记账；每个受益人按链、期、池、清单版本及账户生成唯一执行键，另对工作键做跨版本防重。执行前复算，执行后逐项核对已确认记录。`pending` 不可当成到账；结果不明、回滚或根不一致即暂停受影响批次，按原指令核查，禁止新增发行额度。

### 7.3 守恒与审计

**现有计算口径**：`freeze` 先用 `shares.gross_budget(cap, pool)` 求池毛预算，再以全部最终事件权重作分母。有效工作在冻结时失去领取资格，仍留在分母，分配为零；伪造、重复或未通过验证的请求不构成有效工作。无有效权重不发行、不收费，未发行部分不转给另一侧、不结转。引擎可计算空清单，原生节点则拒绝空窗。

- 保持现行协议费 1%、审计 1%、工作部分 98% 和适用的新账户附加规则；不能先乘 98% 再让引擎扣一次。协议内部拆分和附加费交给现有配置与资格逻辑。按 [units.py](../src/yuki/units.py) 的 `Decimal` 与 `floor_amount` 计算，`floor8` 是兼容别名，当前 `DECIMALS = 12`，不能从显示值反算。
- 逐清单核对 `user_total + treasury + founder + audit + surcharge + unissued = gross_budget`，且两侧毛预算之和不超过父预算；份额取整差额另列为父级未发行。分母、逐项金额、费用和总账任一不符即停。参考[审计经济协议](audit-economy-protocol.md)和[审计计算实现](../src/yuki/audit_economy.py)；其中训练审计 CU 不能直接给推理复验定价，试验复验只走运营预算。
- 建议审核人按 `request_id → assignment_digest → 执行/交付收据 → 裁决 → work_unit_id → claim_id → 执行结果` 双向对账，复算 `verify_manifest_digest` 和 `verify_entry`，核对撤销、缺号、重复和未发行原因。对外发布去标识汇总及承诺，向授权账户提供自己的包含证明。叶子存在不代表漏单为零，需另对网关接单总数与所有终态、在途数做守恒检查。

## 8. 上线条件、指标与回退

**白皮书第 10 节的规划门槛，不是实测结果**：L0 不开放聊天。按目标模型和真实长度分布做端到端联合压测，每 10 分钟同步采样，缺样按不可用处理；仅计当日在线至少 20 小时的合格社区资源。先对每个时段的预留解码吞吐求和，再取全天这些总和的 P10 乘 0.7 得到 `C_d`。不得相加不同时间的峰值。L1 邀请、L2 注册、L3 扩展的规划下限分别为 5,000、50,000、200,000 输出 token/秒，部署前仍需校准。吞吐达标不能替代尾延迟、内存和并发实测。

模型质量与安全、持续容量、隐私与安全验收、运营资金四项连续 14 个完整 UTC 日均通过方可升级。连续 3 个完整日容量不达标降到仍合格的最高级。探针失败、无可用节点、泄露风险或预算耗尽立即停止接新请求；在途仅在安全且有资金时完成，否则终止并按租约规则释放。恢复前重新探测、清理遗留租约并完成对账。[项目状态](STATUS.md)中的链运行检查不能代替推理验收。

**建议监控与行动**：按模型规格、地区和版本聚合，不使用调用方或文本作标签。

| 观察面 | 指标与处置 |
| --- | --- |
| 用户体验 | 网关记录排队、首次可见输出和完整响应 P50/P95/P99、成功交付数 / 已接单数、取消率、拒绝原因。非流式另记节点首 token 与逐 token 间隔，不冒充用户首字延迟。超规格目标停止扩量。 |
| 容量与验证 | 分列预填充速率、解码速率、峰值 KV、可用槽、缺样率、租约超时、复验覆盖率与分歧率。试验入账候选须 100% 复验；缺证据不计，分歧隔离。 |
| 风险与资金 | 监控重复拦截数、重复入账数、孤立预留、删除超期、每千交付 token 实际成本、资金余量、清单差额及确认滞后。重复入账、超预算、非零账差立即停结算；隐私异常同时停派单。 |

## 9. 测试与渐进路线（建议）

现有回归入口：[文本生成](../tests/test_text_lm.py)、[消息签名](../tests/test_text_protocol.py)、[池份额](../tests/test_issuance.py)、[结算](../tests/test_settlement.py)、[金额守恒](../tests/test_settlement_algebra.py)、[原生窗口](../tests/test_native_node.py)。这些是组件依据，不代表下列端到端场景已实现或已通过。

| 阶段 | 必测场景 | 放行标准 |
| --- | --- | --- |
| A. 本地夹具 | 第 2 节正例；另测篡改模型摘要、超长输入、非法 UTF-8、不同规格、重交工作 | 错误被拒绝或隔离；同请求只有一份影子记录，发行恒为零。 |
| B. 受控多节点合成流量 | 两服务节点与独立复验端；并发抢最后一槽、心跳过期、派发后崩溃、旧代迟到、确认丢失、跨期重试、撤权与删除演练 | 任一故障点重启后无超卖、无双重受益、无未解释预留；禁止真实用户数据。 |
| C. 隔离账本演练 | 双池同窗并发、空池、冻结时失格、附加费边界、申诉改判、取整尾差、旧库迁移、重复执行、回滚重放；交换封账顺序 | 独立重算结果一致、父预算只占一次、训练基线不变、账差为零。仅用测试快照，不连接真实部署。 |
| D. 限量服务 | 更换为获准服务的模型，四道门通过后从邀请制开始；演练一键停派、清退、恢复和申诉 | 按第 8 节逐级复评；未批准奖励时仍不发行部署奖励，不将历史请求追认为奖励。 |
| E. 单独评审奖励 | 发布审计结果、参数来源、迁移和回退方案；完成协议、法律、安全与资金审批 | 只允许未来期生效。故障时停新单或暂停执行，保留原期证据和规则，不改已冻结分配。 |

## 10. 明确待定事项

1. **协议与治理**：静态构造器与第 16A 节动态份额如何衔接，历史观测缺失时怎么办，期级分母与节点窗口预算如何统一，首批工作附加规则怎样跨池排序？未决时保持 L0。
2. **模型与运营**：哪一版模型允许面向用户，哪些后端可逐 token 一致，基准负载、质量线、尾延迟上限、现金成本和可承诺配额由谁签发？未定规格不接真实流量。
3. **隐私与审计**：授权处理方、数据地域、结果缓存和证据保留期限、删除后申诉举证、客户端拒绝确认时的仲裁如何落地？未完成审查不开放服务。
4. **验证与账本**：何时可从全量复验转抽检，复验成本与失误责任如何承担，跨版本唯一键、回滚后的执行终局和独立复核权限如何验收？未解决前不降低复验率、不启用生产部署结算。