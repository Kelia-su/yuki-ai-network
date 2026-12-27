# Yuki P0.0 双端传输验收记录

2026-12-27 · 原开发环境 f7a1723 / feat/bible-p0-preflight（仅本地） · Go 1.27.4 · amd64

受控局域网内的独立探针通过 6 项跨系统测试。两端仅运行各自的单文件程序。测试使用固定双文件载荷，下载端只选择 target.bin。每次接收 67,108,864 字节，unused.bin 未生成，SHA-256 均为 355cff2b05f48202f37d7c32f380927a67526783f44b30ae40c76621e13ab956。

|发现方式|Linux → Windows|Windows → Linux|判定依据|
|---|---|---|---|
|Tracker|Tr 67108864|Tr 67108864|内置 Tracker 发现数据源|
|DHT|Hg 67108864|Hg 67108864|私网引导，关闭 Tracker 和 PEX|
|PEX|X 67108864|X 67108864|关闭 DHT，Tracker 仅向接收端提供无目标数据的桥接节点，通过 PEX 发现供种端|

首次 Linux → Windows Tracker 在 15 秒时已收到 41,107,456 字节，超时判失败。完整复测设置下载上限 60 秒、供种 70 秒。六组均校验通过，两端正常退出，测试临时目录已清理。结果仅证明本次环境下的功能，不能保证固定时延或持续吞吐率。

## 构建和复核

- Windows 文件 13,712,384 字节，PE 仅导入系统 kernel32.dll。Linux 文件 13,271,200 字节，ELF 无动态解释器和动态段。
- go vet 通过。开启传输与二进制检查后，本机全套测试连续三轮通过。两端独立自检通过。从工作树重建后，两个文件均与受测文件逐一比对 SHA-256 一致。
- 解压探针包，按 README.md 运行。文件校验清单见 SHA256SUMS.txt。源码包只含 Go 源码、测试、依赖清单和说明。
- 本次仅覆盖受控 IPv4 私网的合成载荷。未验证公网、NAT 穿透、真实模型分发或矿工托管。仍需完成 yuki-miner 自动启动、退出回收和便携包端到端验收。


## 复验原始记录

原始数据提交为 6894d6f。复验基线为本目录 [p2p-sidecar](p2p-sidecar) 完整独立 Go 模块，与原始 Yuki-P0-Source.zip 逐文件一致。上方的本地分支含其他矿工改动，无需检出。两份原始 ZIP 和 bin 目录由原交付文件直接归档。请在本目录执行以下命令。

~~~sh
sha256sum -c SHA256SUMS.txt
python verify.py
python rebuild.py
~~~

Windows 可省略第一条，第二条执行相同校验并核对两个 ZIP 的展开内容、元数据及六组结果。需要 Python 3.10+。第三条使用 Go 1.27.4、amd64、CGO_ENABLED=0，需预缓存模块或允许首次下载依赖。它重建两个文件并逐字节比较，执行 go vet 和三轮含传输与二进制结构检查的本机测试。Go 模块的 [运行说明](p2p-sidecar/README.md) 给出双机命令。实际复测供种 70 秒，下载上限 60 秒。

[原始测试摘要](original-tests.txt) 从当时 gate-lab.log 只提取顶层用例结果与总耗时，共 14 项 × 3 轮。原日志 SHA-256 为 4ddb55f6fbbb287f8fb524e516020f1b39b8477b72782c41ba353fec72055f54。摘要是本机测试记录，不是跨机逐次原始日志或第三方签名。

## 协议和归因范围

[原始六组数据](results.json) 补充的元数据由原版程序 READY 输出、fixture 源码和 verify.py 的独立编码交叉核验。BitTorrent v1（BEP 3），分片 1,048,576 字节，infohash 为 9c962a6dc41a8ced8bf75e3d72625be4d7645525。目标文件占 64 个完整分片，相邻文件占 1 个完整分片。此样本只能验证对齐边界。uTP 已禁用。

[discovery.go](p2p-sidecar/discovery.go) 的 runSeedDHT、runFetchDHT 检查空 Tracker 列表并禁用 PEX。runSeedPEX 只预置桥接端的 unused.bin，checkZeroBridge 检查桥接端没有目标数据。runFetchPEX 只接受经 PEX 发现的供种端提供全部有效数据。PEX 依赖 Tracker 发现桥接端。

首次失败的 2.61 MiB/s 为接收量除以时限的粗估，包含启动与发现。原六次成功传输未留分阶段计时，不能反推其速率。本次范围不包含此前 47 项全库审计修复或主干放行。
