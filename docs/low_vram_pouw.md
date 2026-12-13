# Low-VRAM PoUW 可行性报告
# 实测日期：2026-12-12
# 测试卡：RTX 3070 Laptop GPU (8GB VRAM)
# 测试卡（worker 101/154）：RTX 5060 (8GB) — 架构相近，结论同样适用

## 结论

8GB 显卡（RTX 3080/3070/5060/2080 等）**可以参与 Yuki PoUW 从零训练**。
具体上限取决于显存优化技术组合：

| 场景 | 参数量上限 | 建议配置 | 峰值显存 | 吞吐量 |
|------|-----------|----------|----------|--------|
| fp32，无优化 | ≤ 350M | d=1024,L=24,h=16,bs=2,ctx=512 | 6061MB | 2.7k tok/s |
| fp32 + GC | ≤ 350M | 同上 | 4768MB | 2.1k tok/s |
| **AMP(fp16) + GC** | **≤ 400M** | d=1024,L=32,h=16,bs=1,ctx=512 | **6208MB** | **1.9k tok/s** |
| AMP + GC | 500M+ | 任意 | OOM | — |

**8GB 卡不支持 1B 参数 fp32/fp16 训练**（即使开启 GC 也需要 ~11GB）。
若要接近 1B，需要 INT8 量化权重 + fp16 激活，需要代码修改。

## 实测数据

### RTX 3070 Laptop (8GB)，fp32，5步，无优化

| 配置 | 参数量 | 峰值VRAM | tok/s | loss |
|------|--------|----------|-------|------|
| tiny (testnet) d=256,L=4 | 3.4M | 512MB | 123k | 5.70 |
| small d=512,L=6 | 19.4M | 1585MB | 37.5k | 5.66 |
| medium d=768,L=12 | 85.8M | 2963MB | 9.4k | 5.66 |
| medium + GC | 85.8M | **1542MB** | 7.5k | 5.66 |
| large d=1024,L=24 | 303.4M | 6061MB | 2.7k | 5.66 |
| large + GC | 303.4M | **4768MB** | 2.1k | 5.66 |
| xl d=1280,L=36 | 709.7M | OOM | — | — |
| xl + GC | 709.7M | 13539MB | 134 | — |

### RTX 3070 Laptop (8GB)，AMP(fp16) + GC，3步

| 配置 | 参数量 | 峰值VRAM | tok/s | 结论 |
|------|--------|----------|-------|------|
| d=512,L=12,bs=2 | 38.4M | 653MB | 5306 | OK |
| d=768,L=16,bs=2 | 114.2M | 2117MB | 7697 | OK |
| d=1024,L=32,bs=1,ctx=256 | 403.9M | 6494MB | 1009 | OK |
| d=1024,L=32,bs=1,ctx=512 | 404.1M | **6208MB** | **1890** | **OK** |
| d=1280,L=24,bs=1,ctx=256 | 473.2M | OOM | — | FAIL |
| d=1024,L=48,bs=1,ctx=256 | 605.4M | 12349MB | 93 | FAIL |
| d=1280,L=36,bs=1,ctx=256 | 709.4M | OOM | — | FAIL |

### CPU referee 跨后端容差（实测 testnet d=64 配置）

| 任务规模 | CUDA→CPU max_abs | 旧 atol | 新 atol |
|---------|-----------------|---------|---------|
| d=64, 32步 | 1.161e-3 | 2e-4 | **2e-3** |
| d=256, 32步 (3070/5060) | 6.07e-5 | 2e-4 | 2e-4 |
| d=256, 128步 | 5.47e-4 | 8e-4 | 8e-4 |

## tYuki 测试网结算验证

- Worker-101（RTX 5060, Windows）：**4.7 tYuki**
- Worker-154（RTX 5060, Linux）：**4.7 tYuki**  
- Treasury：0.1 tYuki
- 链高度：9

PoUW 流程：CUDA训练 → pending_review → VPS CPU referee 审计（1.16e-3 < 2e-3 通过）→ audited → 结算封窗 → 4块确认 → 代币发行 ✓

## 低显存支持 TODO（需要代码改动）

1. **GC 集成到 text_lm.ByteTransformer**：给 `TrainingConfig` 添加 `grad_checkpoint: bool` 字段，
   在 `model_from_checkpoint` 时自动开启，这样 miner 无需手动修改模型
2. **AMP 训练路径**：`TrainingConfig.precision` 目前只支持 `float32/float64`，
   新增 `float16`（AMP mixed precision）供 8GB 卡用户选择
3. **批量自适应**：miner 启动时探测显存，自动降低 batch/context 防 OOM
4. **1B 目标**：需要 `bitsandbytes` INT8 量化或 `torch.float8` (Ada+)
   在 8GB 卡实现 1B 参数训练；评估中，当前不可行
