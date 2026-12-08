# Yuki 对外传播包（中文优先）

目标不是“营销一个币”，而是让对的人准确理解三件事：

1. Yuki 在解决什么问题
2. 它凭什么不同
3. 它现在到底到哪一步

---

## 一、定位

### 一句话

> Yuki 是一个实验中的分布式 AI 训练网络：普通 GPU 训练固定片段，独立审计者重放并比对结果，网络只结算可复核的训练。

### 三个关键词

- **可复核**：不是“相信我训练了”，而是“你可以重放我训练了什么”
- **小片段**：单段最多 256 步，消费级 GPU 可以参与
- **审计经济**：审计本身是一份工作，也应该被支付

### 不要用的说法

- ❌ “去中心化 OpenAI”
- ❌ “挑战 Bittensor”
- ❌ “空闲 GPU 躺赚”
- ❌ “代币即将上线”
- ❌ “训练即挖矿，稳赚”

这些会吸引错误人群，也会带来不必要的监管风险。

---

## 二、不同长度的介绍

### 30 字

> 用普通 GPU 训练小模型，审计者重放验证，只结算可复核的训练。

### 100 字

> Yuki 是一个分布式 AI 训练实验。它把训练切成最多 256 步的小片段，worker 提交模型增量和 checkpoint，审计者从同一基线重放并比对结果。只有能复现的片段才能结算。当前是可本地运行的测试网原型，不是主网，也不是聊天服务。

### 300 字

> 今天的模型训练依赖大集群，也依赖对参与者“确实训练了”的信任。Yuki 想解决后者：如果训练发生在互不信任的机器上，网络怎么确认结果？
>
> 它的做法是把训练切成固定的小片段，每个片段绑定基线、语料、配置和步数。worker 训练后提交模型增量、checkpoint 和签名；审计者从同一基线独立重放，逐元素比对 delta、checkpoint 和优化器状态。不能复现的结果不能结算。
>
> 当前项目是一个研究型测试网：原生链、文本训练片段、同后端重放、审计池、挑战和封号都已跑通。三卡真实测试暴露了异构 GPU 的审计匹配问题。它还不是公网主网，没有代币发行，也没有聊天服务。

---

## 三、X / Twitter 线程

### 中文版

**1/6**

大多数“分布式 AI”项目在讲算力聚合。

Yuki 在讲另一个问题：

如果训练发生在互不信任的机器上，你怎么知道对方真的训练了？

**2/6**

我们的答案很笨：

把训练切成最多 256 步的小片段。
worker 提交模型增量 + checkpoint。
审计者从同一基线重新训练。
逐元素比对。

不能复现，就不能结算。

**3/6**

不是抽样，不是投票，不是“多数节点说它对”。

默认模式下，每个结果都要重放。

这很慢，但这是测试网应该先验证的事。

**4/6**

审计本身也是工作，所以审计要被支付。

当前测试网：

1% 协议
1% 审计池
98% 工作奖励

新账户前 20 份工作多 4% 审计附加费，从工作池扣除，不增发。

**5/6**

三卡真实测试：

RTX 3070 + 两张 RTX 5060。

三张卡都训练并提交。
3070 结果被同后端审计通过。
两张 5060 进入 pending_review。

这不是“三卡成功”，而是暴露了真正的问题：
异构 GPU 需要匹配的审计者。

**6/6**

当前状态：

✅ 本地测试网、重放审计、审计经济、挑战、封号
⚠️ 三卡提交跑通，异构审计未解
❌ 公网主网、P2P 共识、代币发行、聊天服务

如果你对“可复核训练”感兴趣，欢迎来挑问题。

GitHub: github.com/Kelia-su/yuki-ai-network

### English version

**1/6**

Most "distributed AI" pitches are about aggregating compute.

Yuki asks a different question:

If training runs on machines that don't trust each other, how do you know a worker actually trained?

**2/6**

Our answer is boring:

Split training into fixed segments of at most 256 steps.
The worker submits a model delta + checkpoint.
An auditor replays from the same baseline.
Compare element by element.

No replay, no settlement.

**3/6**

Not sampling. Not a token vote. Not "the majority says it's fine."

By default, every result is replayed.

It is slow. That is the point of a testnet.

**4/6**

Auditing is work, so auditing is paid.

Current testnet split:

1% protocol
1% audit pool
98% work rewards

A new account pays an extra 4% audit surcharge on its first 20 works, taken from the work pool, not minted.

**5/6**

Three-GPU test: RTX 3070 + two RTX 5060s.

All three trained and submitted.
The 3070 result was audited by the 3070 coordinator.
Both 5060 results went to pending_review.

Not a clean "3/3 success" — it exposed the real constraint:
auditors must match the worker backend.

**6/6**

Current state:

✅ local testnet, replay audit, audit economy, challenges, bans
⚠️ three-GPU submission works; heterogeneous audit is open
❌ public mainnet, P2P consensus, token sale, chat service

If verifiable training interests you, come break it.

GitHub: github.com/Kelia-su/yuki-ai-network

---

## 四、V2EX / 即刻 / 小红书

### V2EX 标题

> [分享创造] 做了一个可复核的分布式 AI 训练测试网，想找人挑问题

### V2EX 正文

大家好，

最近在做一个小项目 Yuki AI Network，方向是“可复核的分布式训练”。

简单说：

- 把训练切成最多 256 步的小片段
- worker 提交模型增量、checkpoint 和签名
- 审计者从同一基线重放，比对 delta / checkpoint / optimizer
- 不能复现的结果不能结算

不是“空闲 GPU 挖矿”，也不是聊天机器人。现在是一个本地/局域网测试网原型，主要想验证：

1. 重放审计能不能真的抓住伪造结果
2. 审计本身怎么定价
3. 异构 GPU 怎么找到匹配的审计者

三卡测试（3070 + 两张 5060）已经跑过：三张卡都能提交，但 5060 的结果 3070 审不了，会进入 pending_review。这个问题比“跑通”更值得讨论。

当前明确没有：公网主网、P2P 共识、代币发行、聊天服务。测试币没有价值。

仓库：https://github.com/Kelia-su/yuki-ai-network

想请教三个问题：

1. 这种“重放比对”在什么场景下会失效？
2. 异构 GPU 审计，除了复制比对还有别的路吗？
3. 小模型分布式训练，有什么真实需求？

欢迎拍砖。

### 即刻 / 小红书

> 做了一个有点“反直觉”的 AI 训练实验：
>
> 不追求更大的模型，先解决“怎么证明你真的训练了”。
>
> 普通 GPU 训练 256 步以内的小片段，审计者从同一基线重放，逐元素比对。不能复现就不能结算。
>
> 三卡测试已跑，异构 GPU 审计还没解。
>
> 不是发币项目，测试币没有价值。想找懂训练和协议的人挑问题。
>
> #AI #分布式训练 #开源

---

## 五、知乎 / 公众号文章结构

标题选项：

- 《如果训练发生在互不信任的机器上，怎么证明它真的训练了？》
- 《我们做了个可复核的分布式训练测试网，然后发现三卡测试并不“成功”》
- 《不追求更大模型，先解决训练验证》

结构：

1. **一个具体问题**：三张卡训练，两张结果审不了
2. **为什么**：后端指纹不同，3070 不能重放 5060
3. **我们的做法**：固定片段、evidence、重放、比对
4. **审计经济**：为什么审计要收费
5. **三卡测试的真实结果**：不是 3/3，而是 1/3 + 2 pending
6. **诚实边界**：不是主网，不是代币，不是聊天服务
7. **下一步**：异构审计、复制比对、公网测试
8. **邀请**：来挑问题

结尾不要放“投资机会”，放 GitHub 和讨论入口。

---

## 六、研究者 / 工程师私信模板

> 你好，我在做一个分布式训练验证的测试网，叫 Yuki。
>
> 核心不是“聚合更多 GPU”，而是“怎么验证一个训练片段真的被训练了”：固定基线、最多 256 步、审计者重放、比对 delta / checkpoint / optimizer。
>
> 我们跑了一个三卡测试，同后端能审，异构 GPU 会 pending。现在想找懂训练/分布式系统的人挑问题，特别是：
> - 跨后端审计容差
> - 复制比对 vs 重放
> - 审计抽样
>
> 仓库在这里：https://github.com/Kelia-su/yuki-ai-network
>
> 不涉及代币销售，测试币无价值。如果没兴趣忽略即可。

---

## 七、发布前要准备的素材

### 必需

- GitHub README 首屏（一屏说清是什么）
- 一张架构图（worker → coordinator → auditor → settlement）
- 一张三卡测试结果表（1 audited + 2 pending）
- 本地 demo 命令和截图
- 诚实边界清单

### 加分

- 30 秒屏幕录制：跑 `python -m yuki demo`
- 审计通过 / 失败对比截图
- 一页 PDF/网页版简介
- 常见问题 FAQ

### 不要做

- 不要用“AI +  crypto = 财富自由”的叙事
- 不要承诺收益、空投、代币价格
- 不要把 `pending_review` 藏起来
- 不要把“重放通过”说成“模型训练正确”
- 不要在无关群组刷链接

---

## 八、两周发布节奏

### 第 1–2 天

- 更新 README 首屏
- 发布中文/英文一页简介
- 准备架构图和 demo 截图

### 第 3–4 天

- 发 X 线程（中英文）
- 发 V2EX / 即刻
- 给 5–10 个具体的研究者/工程师发私信，不群发

### 第 5–7 天

- 收集问题，整理 FAQ
- 把最常见的问题写进 README
- 如果有测试者，记录第一次外部提交

### 第 8–14 天

- 发第二篇技术文章：异构 GPU 审计为什么难
- 公开三卡测试的完整数据
- 招募 3–5 个测试者
- 不急着扩大，先把第一批人服务好

---

## 九、衡量什么

| 指标 | 为什么 |
|---|---|
| GitHub star / fork | 触达，不是成功 |
| 真正跑过 demo 的人数 | 比 star 重要 |
| 外部 issue / 质疑 | 最有价值 |
| 愿意提供 GPU 的测试者 | 下一步的关键 |
| 审计通过率 / 失败原因 | 技术信号 |
| 是否有人指出我们没想到的问题 | 真正的验证 |

不要用代币价格、空投人数、微信群人数衡量这个阶段。

---

## 十、合规与风险

- 不进行代币销售、私募、空投承诺
- 不宣传投资收益
- 明确“测试币无价值”
- 不收集不必要的个人信息
- 公网测试前说明隐私、日志和滥用处理
- 中国大陆公开传播需注意相关法规和平台规则；以开源研究和技术讨论为主

---

## 十一、最值得讲的一个故事

不是“我们三卡跑通了”。

而是：

> 我们以为三卡会一起出块，结果只有一张卡的结果能被审计。
>
> 这迫使我们承认：异构 GPU 的验证问题，比“聚合算力”难得多。
>
> 这就是我们要解决的问题。

真实的不完美，比完美的叙事更能吸引对的人。
