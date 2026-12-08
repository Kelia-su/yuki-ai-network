# 实验：跨卡候选排名（hash + validation loss）

> 这是实验工具，不是审计，也不是结算依据。  
> 它只回答“哪份 checkpoint 在当前固定验证集上 loss 更低”，不回答“哪份训练过程正确”。

## 为什么需要它

当前网络还不能对异构 GPU 做同后端重放。诚实的三张卡会得到三个不同的 checkpoint
哈希，因为浮点 reduction 顺序、cuBLAS/cuDNN kernel、TF32 和驱动版本不同。

如果暂时只能做到：

```
收集候选 → 比较哈希 → 选 validation loss 最小
```

那就把它做成一个**显式的实验流程**，不要把它叫 `audited`。

## 工具

```bash
python scripts/candidate_ranking.py \
  --corpus path/to/corpus.txt \
  --checkpoint 3070=path/to/3070/result.pt \
  --checkpoint 5060-win=path/to/5060-win/result.pt \
  --checkpoint 5060-linux=path/to/5060-linux/result.pt \
  --json ranking.json
```

输出示例：

```
candidate ranking by recomputed validation loss
This is an experiment, not an audit: a low loss does not prove the training path.

rank  label           step  val_loss   perplexity  checkpoint_sha256
1     3070            1     5.511094   247.422     362f1a3df8b80967...
2     5060            1     5.564129   260.898     46976290d8dad091...

unique checkpoint hashes: 2/2 (different hashes are expected across GPUs)
```

`val_loss` 由脚本从 checkpoint 重新计算，不是 worker 自报的训练 loss。

## 从哪里拿 checkpoint

worker 的 `result-request.json` 里有 base64 编码的 checkpoint：

```bash
python - <<'PY'
import base64, json, pathlib
payload = json.loads(pathlib.Path("out/result-request.json").read_text())
pathlib.Path("result.pt").write_bytes(base64.b64decode(payload["checkpoint"]))
PY
```

如果任务已经被协调端接受，`accepted/` 目录里也有按 SHA256 命名的 checkpoint 对象。

## 必须先检查

在比较 loss 之前，确认每份候选：

- checkpoint 的 `step` 等于 assignment 的 `end_step`
- checkpoint 的 corpus 与任务一致
- config 与任务一致
- checkpoint 的 SHA256 与 evidence 头一致
- evidence 签名、assignment、worker 账户绑定正确

脚本会检查 config/corpus 是否一致；不一致时拒绝排序，除非显式
`--allow-incompatible`。但“loss 不可比”不是靠一个开关就能解决的，通常不该比较。

## 怎么读结果

### 哈希

- 跨卡哈希不同：正常
- 同卡哈希不同：也可能，尤其是带 atomics 的算子
- 哈希相同：只说明字节相同，不证明训练正确

**不要把“哈希不同”当成作弊证据。**

### validation loss

- 差异很小：可能是噪声/硬件差异
- 差异很大：需要检查数据、步数、checkpoint、是否训练了验证集
- loss 最低：只说明在这一个固定验证集上最低，不说明模型更好

### 一个诚实的结论模板

> 在固定验证集上，候选 A 的 loss 比 B 低 0.05。  
> 这不能证明 A 的训练路径正确；只能说明 A 的 checkpoint 在这个验证集上表现更好。  
> 三份 checkpoint 的哈希均不同，符合跨卡浮点差异预期。

## 如果要用在测试网

不要直接结算。最低护栏：

1. 候选必须带 checkpoint/evidence 承诺
2. 协调端重新计算 validation loss，不接受 worker 自报 loss
3. 结果标记为 `experimental`，不是 `audited`
4. 奖励冻结，不立即发放
5. 对胜者做随机重放/挑战；失败则作废
6. 记录哈希差异和 loss 差异，作为研究数据

即使这样，它仍然不是训练正确性证明：

- 可以通过在验证集上过拟合来降低 loss
- 可以通过只训练少量步数再挑选来操纵排名
- 跨卡候选之间没有“同一计算”的证明

## 推荐的实际顺序

1. **离线**：三张卡跑同一片段，收集 checkpoint
2. 用本脚本比较 hash、val loss、step
3. 记录跨卡差异，不结算
4. 如果差异可接受，再把“validation loss 筛选”作为测试网实验
5. 最终仍然要回到同后端重放或复制比对

## 一句话

哈希用于完整性，validation loss 用于排序，重放用于正确性。  
这个脚本只做前两件事，不假装做第三件。
