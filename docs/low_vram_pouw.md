# Low-VRAM PoUW 可行性报告
# 实测日期：2026-12-12 / 2026-12-13（更新）
# 测试卡：RTX 3070 Laptop GPU (8GB VRAM)
# 测试卡（worker 101/154）：RTX 5060 (8GB) — 架构相近，结论同样适用

## 结论（更新）

`grad_checkpoint=True` + `amp=True` 已集成进 `TrainingConfig` 和 `run_steps()`。
8GB 显卡可以参与 Yuki PoUW 从零训练，实测上限为 **~511M 参数（约 0.5B）**：

| 场景 | 参数量 | 峰值显存 | 吞吐量 |
|------|--------|---------|--------|
| 普通 fp32（无优化） | ≤ 400M | 6490MB | 1.9k tok/s |
| GC only | ≤ 500M | 8066MB | 438 tok/s |
| **GC + AMP（推荐）** | **≤ 511M** | **7925MB** | **351 tok/s** |
| 1B（gc only） | 681M | 10500MB | 55 tok/s（FAIL — OOM） |
| 1B（gc+amp） | 681M | OOM | — |

**8GB 单卡不支持 1B 参数 from-scratch 训练**，即使 GC+AMP 也需要约 10.5GB。

---

## 实测数据（2026-12-13 AMP+GC 增量）

### RTX 3070 Laptop (8GB)，AMP + GC，5步基准

| 配置 | 参数量 | 峰值VRAM | tok/s | 状态 |
|------|--------|---------|-------|------|
| 100M-plain (d512/L8/b4/c256) | 25.6M | 697MB | 20499 | OK |
| 100M-gc | 25.6M | 476MB | 16484 | OK（GC 节省 32%）|
| 100M-gc-amp | 25.6M | 662MB | 12737 | OK（AMP 在小模型略增显存）|
| 200M-gc | 85.6M | 1770MB | 5885 | OK |
| 200M-gc-amp | 85.6M | 1371MB | 4078 | OK（AMP 节省 22%）|
| 400M-gc | 202M | 3778MB | 1775 | OK |
| 400M-gc-amp | 202M | 4671MB | 1328 | OK（AMP 在 b=1 时开销 > 收益）|
| 600M-gc-amp-b2-c128 | 316M | 4990MB | 1282 | OK（**最佳性价比配置**）|
| 800M-gc-amp-b1-c256 | 395M | 7758MB | 408 | OK |
| **700M-b2-c256** | **511M** | **7925MB** | **351** | **OK（最大可行）** |
| 720M-b2-c128 | 539M | 8356MB | 130 | OVER |
| 800M-b2-c128 | 568M | 12707MB | 99 | FAIL |

### 32-步 PoUW 段实测（700M，testnet 段长）

```
参数量:   511.2M
显存峰值: 7925 MB / 8192 MB
32步耗时: 46.8s
吞吐量:  350 tok/s
损失轨迹: [5.793, 5.689, 5.641, 5.631]（step 2/10/18/26）
损失均值: 5.6606
配置: d1536/L18/h24/ff6144/ctx256/batch2 + GC + AMP
```

### AMP 显存分析

AMP 在小批次（b=1）时对小模型反而增加显存：GradScaler buffer + fp32 参数仍占主导。
当 batch ≥ 2 且 context ≥ 128 时，fp16 激活量足够大，AMP 节省 15–30%。

---

## 旧数据（2026-12-12，fp32 基准）

### RTX 3070 Laptop (8GB)，fp32，5步，无优化

| 配置 | 参数量 | 峰值VRAM | tok/s |
|------|--------|---------|-------|
| tiny (testnet) d=256,L=4 | 3.4M | 512MB | 123k |
| small d=512,L=6 | 19.4M | 1585MB | 37.5k |
| medium d=768,L=12 | 85.8M | 2963MB | 9.4k |
| medium + GC | 85.8M | 1542MB | 7.5k |
| large d=1024,L=24 | 303.4M | 6061MB | 2.7k |
| large + GC | 303.4M | 4768MB | 2.1k |
| xl d=1280,L=36 | 709.7M | OOM | — |

---

## CPU 裁判跨后端容差（实测 testnet d=64）

| 任务规模 | CUDA→CPU max_abs | 新 atol |
|---------|-----------------|---------|
| d=64, 32步 | 1.161e-3 | **2e-3** |
| d=256, 32步 | 6.07e-5 | 2e-3 |
| d=256, 128步 | 5.47e-4 | 8e-3 |

---

## tYuki 测试网结算验证（已完成）

- Worker-101（RTX 5060, Windows）：**4.7 tYuki**
- Worker-154（RTX 5060, Linux）：**4.7 tYuki**
- Treasury：0.1 tYuki，链高度：9

---

## 1B 目标路径

单卡 8GB 不支持 1B from-scratch。可行路线：

| 路径 | 技术 | 现状 |
|------|------|------|
| **Pipeline Pod** | 2张卡分 layer（L0-L11 / L12-L23） | 需要代码支持 |
| **DiLoCo** | 每卡独立训练 ≤511M，delta 合并 | `scripts/lora_diloco.py` 有框架 |
| **INT8 量化** | bitsandbytes 量化参数 | 需要 bitsandbytes 依赖 |
| **ZeRO-3** | 参数/梯度分片 | 需要 InfiniBand，不适合分散矿工 |
