# Yuki P0.0 准入探针

本目录基于 `f7a1723` 独立开发，原工作区尚未提交的审计修复未合入。探针仅使用内存即时生成的固定双文件测试载荷，不接收外部种子，不接触钱包或凭据：

- **默认自检模式**（省略 `--mode`）：保持不变，仅允许 `127.0.0.1` 本机单进程回环自检。
- **配对模式**（`--mode seed` / `--mode fetch`）：支持 `127.0.0.1` 或受控私有实验网内显式指定的 RFC 1918 私有 IPv4 字面量，提供默认 Tracker 配对（省略 `--discovery`）、无 Tracker 隔离 DHT 配对（`--discovery dht`）与桥接隔离 PEX 配对（`--discovery pex`）。

此处的二进制仅用于 P0.0 阶段开发探针实验，不是生产矿工程序，不能替代正式 Sidecar，亦未接入业务层。

## 编译与本地自检

在本目录使用 Go 编译 Windows 与 Linux 静态二进制（输出目录须位于本机本地盘符的真实绝对目录；模块缓存就绪后离线环境设 `$env:GOPROXY = 'off'`）：

~~~powershell
$dir = 'D:\YukiRuntime\p0-go'
New-Item -ItemType Directory -Force $dir | Out-Null
$env:CGO_ENABLED = '0'
$env:GOPROXY = 'off'
$env:GOARCH = 'amd64'
$tags = 'noboltdb,nosqlite,nowebtorrent'

$env:GOOS = 'linux'
go build -trimpath -tags $tags -ldflags '-s -w' -o "$dir\yuki-p2p" .
if ($LASTEXITCODE) { throw 'linux build failed' }

$env:GOOS = 'windows'
go build -trimpath -tags $tags -ldflags '-s -w' -o "$dir\yuki-p2p.exe" .
if ($LASTEXITCODE) { throw 'windows build failed' }

& "$dir\yuki-p2p.exe" --allow-lan-peers --cache-dir $dir
~~~

Linux 原生默认自检须使用已存在、无符号链接重定向的绝对缓存目录：

~~~bash
mkdir -p /var/tmp/yuki-cache
./yuki-p2p --allow-lan-peers --cache-dir /var/tmp/yuki-cache
~~~

### 显式启用（Opt-in）开关与本地回环测试

- `--allow-lan-peers`：所有运行模式均强制要求显式传入，未传入直接拒绝执行（退出码 `2`）。
- 默认离线单元测试（不建连传数据）：仅校验地址隔离策略、CLI 参数拒绝边界与配对参数解析。
- `YUKI_PROBE_TEST=1`：显式启用本机 `127.0.0.1` 回环传输集成测试（含 `TestTransfer`、`TestPairLoopback`、`TestDHTDiscovery`、`TestPEXDiscovery` 等回环与目录清理用例）；未设置时自动跳过。
- `YUKI_PROBE_BIN=<输出目录>`：显式启用编译产物 PE/ELF 静态结构检查（`TestBinaries`）；未设置时自动跳过。

~~~powershell
$env:CGO_ENABLED = '0'; $env:GOPROXY = 'off'
go test -tags 'noboltdb,nosqlite,nowebtorrent' .
$env:YUKI_PROBE_TEST = '1'
go test -count=1 -v -tags 'noboltdb,nosqlite,nowebtorrent' .
Remove-Item Env:YUKI_PROBE_TEST
~~~

## 模式与 CLI 参数约束

### 运行模式对比

| 模式 | CLI 组合 | 拓扑与发现路径 | DHT / PEX 状态 | 就绪输出与验收判据 |
| --- | --- | --- | --- | --- |
| 默认自检 | 省略 `--mode`（禁传 `--discovery`、`--listen`、`--tracker`、`--dht`） | 单进程固定 `127.0.0.1`，内置 `seed`、`fetch` 与封闭 HTTP Tracker | DHT 关闭，PEX 关闭 | 仅校验 `PeerSourceTracker`（`sources=Tr:67108864`），打印 `PASS loopback tracker ...` 退出 |
| 默认 Tracker 配对 | `--mode seed` / `fetch`（省略 `--discovery`） | 双进程；`seed` 运行封闭 HTTP Tracker，`fetch` 必填 `--tracker IP:port` | PEX 开启；未传 `--dht` 时 DHT 关闭（传入时仅指向该隔离节点） | `seed` 打印 `READY tracker=IP:port ...` 驻留；`fetch` 仅校验 `sources=Tr:67108864`，打印 `PASS fetch ...` 退出 |
| 隔离 DHT 配对 | `--mode seed` / `fetch` + `--discovery dht` | 双进程无 Tracker；`seed` 在 `--listen` 上内嵌隔离 DHT bootstrap，`fetch` 仅传 `--dht IP:port` | 仅使用该隔离 DHT 引导节点；PEX 关闭 | `seed` 打印 `READY bootstrap=IP:port`（含节点信息）驻留；`fetch` 期望 `sources=Hg:67108864` 或 `Ha`（`sources=Ha:67108864`） |
| 隔离 PEX 配对 | `--mode seed` / `fetch` + `--discovery pex` | 双进程；`seed` 绑定双隔离 HTTP Tracker 与无目标数据的 `bridge`，`fetch` 传入 `--tracker IP:port` 仅连接 `bridge` Tracker | DHT 关闭；PEX（BEP 11）开启 | `seed` 打印 `READY tracker=IP:port`（仅暴露 `bridge`）驻留；`fetch` 经 `bridge` PEX 直连 `seed`，仅接受 `sources=X:67108864` |

### CLI 参数约束

| 参数 | 适用范围与校验规则 |
| --- | --- |
| `--allow-lan-peers` | 所有模式必填布尔开关；缺失或为 `false` 时以退出码 `2` 拒绝执行。 |
| `--cache-dir <dir>` | 所有模式必填；须为已存在、无符号链接重定向的绝对目录（Windows 须为本地盘符，拒绝 UNC/设备路径）。 |
| `--mode <seed/fetch>` | 省略为单进程默认自检；传 `seed` 或 `fetch` 进入双进程配对模式。 |
| `--discovery <dht/pex>` | 仅配对模式可选；省略为默认 Tracker 配对，`dht` 为无 Tracker 隔离 DHT 配对，`pex` 为桥接隔离 PEX 配对。 |
| `--listen <IPv4>` | 仅配对模式可用，默认 `127.0.0.1`；跨主机时各主机须显式传入本机 RFC 1918 IPv4 字面量。 |
| `--tracker <addr>` | 默认自检与 `--discovery dht` 禁传；`--discovery pex` 下 `seed` 禁传、`fetch` 必填 `IP:port`（仅桥接 Tracker）；默认配对下 `seed` 可选 `IP[:port]`（须与 `--listen` 同 IP）、`fetch` 必填 `IP:port`。拒绝 `http://` URL。 |
| `--dht <IP:port>` | 默认自检与 `--discovery pex` 禁传；`--discovery dht` 下 `seed` 禁传（使用内嵌 bootstrap）、`fetch` 必填非零端口 `IP:port`；默认配对下双端可选非零端口 `IP:port`。须与 `--listen` 同作用域。 |
| `--timeout <dur>` | 运行超时上限，范围 `(0, 10m]`，默认 `90s`；`seed` 驻留至超时或 `Ctrl+C`。 |

## Windows / Linux 配对运行指令

以下示例在隔离私有实验网内以 Windows 主机 `192.168.1.10`（缓存目录 `D:\YukiRuntime\p0-go`）与 Linux 主机 `192.168.1.11`（缓存目录 `/var/tmp/yuki-cache`）配对。运行前须确保双端缓存目录均已存在且无符号链接，并在实验网防火墙中按模式放行端口：

- **`--discovery dht`**：放行双端监听 IP 之间的 DHT `bootstrap`/节点 UDP 端口，以及 `fetch` 访问 `seed` 的 `peer` TCP 端口。
- **`--discovery pex`**：放行 `fetch` 访问 `seed` 监听 IP 上的 `bridge` `tracker`、`bridge` `peer` 与 `seed` `peer` TCP 端口。
- **默认 Tracker 配对**：放行 `fetch` 访问 `seed` 监听 IP 上的 `tracker` 与 `peer` TCP 端口。

### 1. 隔离 DHT 配对（`--discovery dht`，Windows Seed -> Linux Fetch）

1. **Windows 启动 `seed`（内嵌隔离 bootstrap，不传 `--dht` 与 `--tracker`）**：

~~~powershell
$cache = 'D:\YukiRuntime\p0-go'
New-Item -ItemType Directory -Force $cache | Out-Null
& "$cache\yuki-p2p.exe" --allow-lan-peers --cache-dir $cache --mode seed --discovery dht --listen 192.168.1.10 --timeout 5m
# 等待标准输出打印 READY 行，记录其中的 bootstrap=192.168.1.10:<port>
~~~

2. **Linux 启动 `fetch`（传入 `--dht 192.168.1.10:<port>`，无 Tracker，PEX 自动关闭）**：

~~~bash
mkdir -p /var/tmp/yuki-cache
chmod +x ./yuki-p2p
./yuki-p2p --allow-lan-peers --cache-dir /var/tmp/yuki-cache --mode fetch --discovery dht --listen 192.168.1.11 --dht 192.168.1.10:<port> --timeout 90s
# 期望 PASS 输出中有效载荷来源为 sources=Hg:67108864（或 Ha，即 sources=Ha:67108864）
~~~

### 2. 隔离 PEX 配对（`--discovery pex`，Windows Seed -> Linux Fetch）

1. **Windows 启动 `seed`（在 `--listen` 绑定隔离 Tracker 与 `bridge`，不传 `--tracker` 与 `--dht`）**：

~~~powershell
$cache = 'D:\YukiRuntime\p0-go'
New-Item -ItemType Directory -Force $cache | Out-Null
& "$cache\yuki-p2p.exe" --allow-lan-peers --cache-dir $cache --mode seed --discovery pex --listen 192.168.1.10 --timeout 5m
# 等待标准输出打印 READY 行，记录其中的 tracker=192.168.1.10:<port>（仅含 bridge 的隔离 Tracker）
~~~

2. **Linux 启动 `fetch`（`--tracker` 仅连接 `bridge` Tracker，DHT 自动关闭）**：

~~~bash
mkdir -p /var/tmp/yuki-cache
chmod +x ./yuki-p2p
./yuki-p2p --allow-lan-peers --cache-dir /var/tmp/yuki-cache --mode fetch --discovery pex --listen 192.168.1.11 --tracker 192.168.1.10:<port> --timeout 90s
# 仅接受全部目标有效载荷来自 PEX：PASS 输出须为 sources=X:67108864
~~~

### 3. 默认 Tracker 配对（省略 `--discovery`，Windows Seed -> Linux Fetch）

~~~powershell
# Windows seed：等待打印 READY tracker=192.168.1.10:<port> ...
$cache = 'D:\YukiRuntime\p0-go'
& "$cache\yuki-p2p.exe" --allow-lan-peers --cache-dir $cache --mode seed --listen 192.168.1.10 --timeout 5m
~~~

~~~bash
# Linux fetch：期望 PASS 输出含 sources=Tr:67108864
./yuki-p2p --allow-lan-peers --cache-dir /var/tmp/yuki-cache --mode fetch --listen 192.168.1.11 --tracker 192.168.1.10:<port> --timeout 90s
~~~

### 4. 方向互换（Linux Seed -> Windows Fetch）与本机回环

若由 Linux（`192.168.1.11`）作为 `seed`、Windows（`192.168.1.10`）作为 `fetch`，双端同样显式指定 `--allow-lan-peers` 与各自 `--listen`：

~~~bash
# Linux seed（按模式选择 --discovery dht 或 --discovery pex）
./yuki-p2p --allow-lan-peers --cache-dir /var/tmp/yuki-cache --mode seed --discovery dht --listen 192.168.1.11 --timeout 5m
./yuki-p2p --allow-lan-peers --cache-dir /var/tmp/yuki-cache --mode seed --discovery pex --listen 192.168.1.11 --timeout 5m
~~~

~~~powershell
# Windows fetch（分别填入 Linux READY 打印的 bootstrap 端口或 bridge tracker 端口）
$cache = 'D:\YukiRuntime\p0-go'
& "$cache\yuki-p2p.exe" --allow-lan-peers --cache-dir $cache --mode fetch --discovery dht --listen 192.168.1.10 --dht 192.168.1.11:<port> --timeout 90s
& "$cache\yuki-p2p.exe" --allow-lan-peers --cache-dir $cache --mode fetch --discovery pex --listen 192.168.1.10 --tracker 192.168.1.11:<port> --timeout 90s
~~~

`fetch` 退出码为 `0` 后，在 `seed` 终端按 `Ctrl+C` 结束进程（或等待 `--timeout` 到期）。单机双进程回环验证时，双端均显式传入 `--allow-lan-peers` 与 `--listen 127.0.0.1`，并将 `fetch` 的 `--dht` 或 `--tracker` 指向 `READY` 输出的 `127.0.0.1:<port>`。

## 受控私有实验网限制与临时目录清理

- **严格地址白名单与防泄漏**：严禁接入公网或产生任何公网 BT 流量。仅接受 `127.0.0.1` 或 RFC 1918 私有 IPv4 字面量（`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`）；拒绝域名（含 `localhost`，全程无 DNS 解析）、`0.0.0.0`、`127.0.0.2` 等其他回环段、链路本地 `169.254.0.0/16`、CGNAT `100.64.0.0/10`、多播、公网 IP 及所有 IPv6 地址。
- **作用域与协议封锁**：`--listen`、`--tracker`、`--dht` 必须同为 `127.0.0.1` 或同为 RFC 1918 地址。忽略系统 HTTP 代理环境变量，禁用 IPv6、uTP、UDP Tracker、WebTorrent、WebSeed、本地服务发现（LPD）与默认端口映射；内置 HTTP Tracker 仅服务单一固定 `info_hash` 并校验来源 IP；DHT 绝不加载公共引导节点。
- **运行边界与临时目录清理**：每次运行在 `--cache-dir` 下创建独立临时子目录（`yuki-*`），在正常退出、超时或 `Ctrl+C` 中断时自动完整清理。

## 验证范围与边界声明

- **载荷与静态二进制核验**：固定测试数据采用 BEP 3（`1 MiB` 分块），仅下载并校验首个文件 `probe/target.bin`（`67108864` 字节，SHA-256 为 `355cff2b05f48202f37d7c32f380927a67526783f44b30ae40c76621e13ab956`），第二个文件 `probe/unused.bin` 已完成字节必须为 `0`。Windows `amd64` PE 导入表仅含 `kernel32.dll`，Linux `amd64` ELF 无动态解释器与动态段，体积均小于 `15000000` 字节；静态结构检查不能替代 Linux 实机运行。
- **按模式隔离度量发现来源**：
  - 默认自检与省略 `--discovery` 的配对模式仅校验 `PeerSourceTracker`（`sources=Tr:67108864`）；在默认配对下附加 `--dht` 或开启客户端 PEX 不构成独立 DHT/PEX 发现证明，独立发现验证须显式使用 `--discovery dht` 或 `--discovery pex`。
  - `--discovery dht` 禁用 Tracker 与 PEX，仅通过内嵌隔离 DHT 引导节点完成无 Tracker 发现与传输（期望 `sources=Hg:67108864` 或 `Ha`）。
  - `--discovery pex` 禁用 DHT，`seed` 仅被动接受入站连接且不向对外 `bridge` Tracker 宣告，`bridge` 不持有目标文件分块，强制 `fetch` 仅经 BEP 11 PEX 获知并直连 `seed` 下载全部有效载荷（仅接受 `sources=X:67108864`）。
- **受控环境局限**：上述模式均限于 `127.0.0.1` 或直连路由可达的 RFC 1918 私有实验网与合成内存载荷，不覆盖公网路由、NAT 穿透/打洞、uTP 或外部真实种子场景。
- **无测试结果宣称与非业务集成**：本文档仅定义构建、运行指令与验收判据，不宣称任何本机或跨主机实测已执行或通过；本程序仅为底层独立实验探针，不是正式矿工程序或生产 Sidecar，亦未与任何业务层代码集成。
