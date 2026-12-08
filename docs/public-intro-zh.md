# Yuki AI Network：让普通 GPU 一起训练，并让训练结果可以被复核

> 一句话：Yuki 是一个实验中的分布式 AI 训练网络。参与者用 GPU 训练固定的小片段，审计者从同一基线独立重放并比对结果，网络按可验证的计算量结算。

---

## 1. 为什么需要 Yuki

今天训练一个像样的模型，通常需要：

- 大量 GPU
- 高速互联
- 一个中心化集群
- 对参与者“确实训练了”的信任

前三个是工程问题，第四个是协议问题。

Yuki 关注的是第四个问题：

> 如果训练发生在很多互不信任的机器上，网络怎么知道某台机器真的训练了，而不是提交了一个伪造的增量？

大多数“分布式 AI”项目用代币激励来回答，但没有回答验证问题。Yuki 的答案是：

**把训练切成可重放的小片段，让独立审计者从同一基线重新训练，并逐元素比对结果。**

---

## 2. 它怎么工作

```mermaid
flowchart LR
    W[Worker GPU] -->|1. 训练固定片段| W
    W -->|2. 提交 evidence + checkpoint| C[Coordinator]
    C -->|3. 同一后端重放| A[Auditor]
    A -->|4. 比对 delta / loss / optimizer| C
    C -->|5. 通过| S[Settlement Window]
    C -->|6. 不通过| R[Reject / Challenge]
    S -->|7. 4 个区块后| P[Reward Confirmed]
```

### 一个训练片段包含什么

- 固定基线 checkpoint
- 固定语料
- 固定配置：层数、宽度、上下文长度、batch、学习率
- 固定步数范围，单片段最多 **256 步**
- 结果：模型增量 delta、最终 checkpoint、loss 轨迹、签名

### 审计者检查什么

1. worker 签名是否绑定 assignment 和 evidence
2. checkpoint 的 SHA256 是否与 evidence 头一致
3. checkpoint 的 step 是否等于 `end_step`
4. worker checkpoint 减去 baseline，是否等于提交的 delta
5. 从 baseline 独立重放同样步数，delta 是否在容差内
6. worker 的 AdamW 状态是否与重放一致
7. 如果以上都通过，work 才进入 `audited`

诚实说明：

> 这证明的是“这个片段被正确重放”，不是“模型已经收敛”，也不是“训练一定有意义”。

---

## 3. 三个值得关注的设计

### 3.1 可复核训练，而不是“信任我”

默认模式下，每个结果都要重放。

不是抽样，不是投票，不是“多数节点说它对”。

重放失败的结果不能结算。

### 3.2 审计本身也是一份工作

训练和审计都消耗算力，所以审计也应该被支付。

当前测试网规则：

| 流向 | 比例 |
|---|---|
| 协议费 | 1% |
| 审计池 | 1% |
| 工作奖励 | 98% |

新账户前 20 份工作：

| 流向 | 比例 |
|---|---|
| 协议费 | 1% |
| 基础审计 | 1% |
| 新账户附加费 | 4% |
| 工作奖励 | 94% |

附加费从工作池扣除，不是额外增发。

### 3.3 低门槛，而不是“先买一张 H100”

- 单卡可以参与
- 片段最多 256 步
- 支持消费级 GPU
- 审计按 CU 计量：1 CU = 1 参考 GPU 秒；CPU 审计秒数按 63:1 折算

这不是“用 4090 训练 GPT-5”。它适合：

- 小模型
- 微调
- 教学实验
- 分布式训练协议研究

---

## 4. 现在到哪一步了

| 能力 | 状态 |
|---|---|
| 原生测试网、账户、签名、转账、单生产者出块 | ✅ 本地/局域网可用 |
| 文本训练片段、checkpoint、evidence | ✅ |
| 同后端独立重放审计 | ✅ |
| 1% + 1% + 4% 结算拆分 | ✅ |
| 审计池、任务级审计奖励、4 块确认 | ✅ |
| 256 步上限 | ✅ |
| 挑战、重放、封号 | ✅ |
| 3 卡真实局域网测试 | ⚠️ 已跑通提交；同后端审计通过，异构 GPU 结果进入 `pending_review` |
| 公网 HTTPS 接入 | ⚠️ 当前代码只支持 loopback/私网，需要反代或 VPN |
| P2P 共识、真正开放的公网测试网 | ❌ 未实现 |
| 代币发行、主网、聊天服务 | ❌ 没有 |

### 3 卡测试说明了什么

我们用 RTX 3070 + 两张 RTX 5060 跑了一个真实局域网测试：

- 三张卡都完成了训练并提交
- 3070 的结果被同后端协调端审计通过
- 两张 5060 的结果进入 `pending_review`

这不是失败，而是暴露了当前协议的关键约束：

> 审计者必须和 worker 使用同一后端。异构 GPU 需要匹配的审计者，或者复制比对机制。

这比“三卡都成功”更值得公开，因为它定义了下一步要解决的问题。

---

## 5. 你可以怎么参与

### 跑一遍本地演示

```bash
git clone https://github.com/Kelia-su/yuki-ai-network
cd yuki-ai-network
python -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python -m yuki demo
.venv/bin/python -m pytest
```

### 读白皮书，挑问题

- [Whitepaper v0.7](whitepaper-v0.7-en.md)
- [Review notes](review-notes-v0.7-en.md)
- [Status](STATUS.md)

我们更想要“这个假设不成立”，而不是“看起来很厉害”。

### 有 GPU 的测试者

我们正在寻找：

- 有单卡/多卡消费级 GPU 的个人
- 愿意跑固定片段并反馈审计结果
- 愿意测试异构 GPU 的审计匹配
- 愿意 review 协议或代码的工程师

### 研究员和工程师

可以帮忙的方向：

- 跨后端审计容差
- 复制比对与挑战机制
- 审计抽样
- P2P 任务分发
- 训练正确性证明
- 反女巫与身份
- 小模型训练效果评估

---

## 6. 它不是什么

为了避免误解：

- **不是聊天机器人**：没有可用的 chat 服务。
- **不是 GPU 租赁市场**：没有买卖算力的撮合。
- **不是已经发行的代币**：测试 YUKI 没有价值，没有销售，没有空投。
- **不是完全去中心化**：当前是单生产者测试网加中心化协调端。
- **不是训练证明的终局**：重放审计证明片段被重放，不证明模型收敛或数据合法。

---

## 7. 为什么现在做

三件事同时发生了变化：

1. 消费级 GPU 的显存和算力足够训练小模型
2. 小模型在边缘设备上越来越有用
3. 分布式训练的验证问题仍然没有好答案

Yuki 不是在解决“如何训练更大的模型”，而是在解决：

> 当训练者互不信任时，训练结果如何被确认？

这是一个协议问题，不是算力问题。

---

## 8. 诚实边界

- 当前代码是研究原型，不是生产系统
- 测试网是中心化协调端，不是公链
- 审计是重放比对，不是零知识证明
- 信任模式会跳过大部分重放，只适合测试
- 没有经过独立安全审计
- 没有代币发行计划
- 3 卡测试只验证了提交和同后端审计，不验证大规模吞吐
- 跨厂商 GPU 审计仍未解决

如果你能接受这些边界，欢迎一起把它做得更可信。

---

## 9. 链接

- GitHub: https://github.com/Kelia-su/yuki-ai-network
- 白皮书: [docs/whitepaper-v0.7-en.md](whitepaper-v0.7-en.md)
- 实现状态: [docs/STATUS.md](STATUS.md)
- 常见问题: [docs/faq-zh.md](faq-zh.md)
- 异卡候选排名实验: [docs/experimental-candidate-ranking.md](experimental-candidate-ranking.md)
- 3 卡测试: [docs/three-gpu-block-test.md](three-gpu-block-test.md)
- 审计经济: [docs/audit-economy-protocol.md](audit-economy-protocol.md)
- 传播包: [docs/launch-kit-zh.md](launch-kit-zh.md)
- 单页介绍: [site/index.html](../site/index.html)
