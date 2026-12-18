# Yuki 钱包使用指南

> 适用版本：testnet · 单位 tYUKI（无价值）  
> [English edition](wallet-guide-en.md)

---

## 概念速览

| 文件 | 作用 |
|---|---|
| `*.yukibak` | 加密 keystore，存放加密后的主种子 |
| `wallet-state.json` | 本地账户状态缓存（余额/nonce/密钥版本） |
| 恢复码 | 明文主种子的 Crockford Base32 编码，丢失则钱包不可恢复 |

**持有恢复码 = 持有资产控制权。** 请抄写到纸上，不要截图、不要存云端。

地址格式：`yki1` + 64 位小写十六进制（共 68 个字符）。

---

## 安装

```bash
git clone https://github.com/Kelia-su/yuki-ai-network.git
cd yuki-ai-network
pip install -e .
```

---

## 快速上手

### 1. 创建钱包

```bash
python -m yuki wallet create \
  --keystore my-wallet.yukibak \
  --name alice
```

输入密码后，输出示例：

```
account      alice
address      dac726200ae94b5ca4...
keystore     my-wallet.yukibak
state        wallet-state.json
recovery code (write it down; it is not stored in plaintext anywhere):
  ABCD-EFGH-1234-5678-...
```

**立刻抄写恢复码。** 它只显示一次，keystore 文件里没有明文副本。

---

### 2. 查看余额和地址

```bash
python -m yuki wallet info \
  --keystore my-wallet.yukibak
```

输出：

```
account      alice
address      yki1dac726200ae94b5ca4...
key version  1
nonce        0
balance      9.400000000000 tYUKI
```

---

### 3. 发起转账

```bash
python -m yuki wallet send \
  --keystore my-wallet.yukibak \
  --to yki1f741e90670b5ba14032e0ed97... \
  --amount 1
```

- `--fee` 默认 `0.000001`（链上最低手续费），通常不需要改
- `--to` 接受 `yki1...` 前缀地址或裸 64 位 hex
- 转账在本地 `wallet-state.json` 里执行；通过节点 RPC 广播到链上请见下方**广播**章节

---

### 4. 从恢复码还原钱包

```bash
python -m yuki wallet restore \
  --keystore recovered.yukibak \
  --name alice
```

运行后会通过 `getpass` 提示输入恢复码（不会出现在终端历史里）。

---

## 离线签名 + 广播（冷钱包流程）

适合把私钥放在离线机器上的场景：

**步骤一：离线机器签名**

```bash
python -m yuki wallet sign \
  --keystore my-wallet.yukibak \
  --to yki1f741e90670b5ba14... \
  --amount 1 \
  --out tx.json
```

生成 `tx.json`，包含签名后的完整交易，不含私钥。

**步骤二：联网机器广播**

```bash
python -m yuki wallet submit --tx tx.json
```

---

## 密钥轮换

换一套新密钥，账户地址不变：

```bash
python -m yuki wallet rotate \
  --keystore my-wallet.yukibak
```

轮换后旧密钥签名的交易立即失效。如需延迟激活（例如多 1000 块后生效）：

```bash
python -m yuki wallet rotate \
  --keystore my-wallet.yukibak \
  --activation-delay 1000
```

---

## 查看交易历史

```bash
# 显示最近 20 条
python -m yuki wallet history --limit 20

# 验证历史记录链没有被篡改
python -m yuki wallet history --verify
```

---

## 通过节点 RPC 广播转账

`wallet send` 默认只更新本地 `wallet-state.json`。要把交易发到链上，需要通过节点 RPC：

```bash
# 1. 生成签名交易文件
python -m yuki wallet sign \
  --keystore my-wallet.yukibak \
  --to yki1<收款地址> \
  --amount 1 \
  --out tx.json

# 2. 通过节点提交（需要节点地址和 LAN token）
curl -X POST https://yukiainetwork.com/yuki-api/transfer \
  -H "Content-Type: application/json" \
  -H "X-Yuki-Lan-Token: <token>" \
  -d @tx.json
```

测试网公开 RPC 只开放只读接口（`/health`、`/block`、`/account`），写接口需要 LAN token，请联系节点运营者获取。

---

## 常见问题

**Q：忘记密码怎么办？**  
用恢复码重新 `restore` 一个新 keystore，设置新密码。keystore 密码只用来保护本地文件，链上资产不受影响。

**Q：keystore 文件损坏或丢失怎么办？**  
只要有恢复码就能重建：`wallet restore`。恢复码丢失则无法恢复。

**Q：`wallet-state.json` 和链上状态不同步怎么办？**  
删除本地 `wallet-state.json`，重新通过 `/account/<地址>` 接口拉取最新链上状态，然后重建本地状态文件。

**Q：测试网的 tYUKI 有价值吗？**  
没有。测试网资产不会映射到主网，仅用于协议测试。

---

## 附：常用命令速查

```bash
# 创建
python -m yuki wallet create --keystore my-wallet.yukibak --name alice

# 查余额
python -m yuki wallet info --keystore my-wallet.yukibak

# 转账
python -m yuki wallet send --keystore my-wallet.yukibak --to yki1... --amount 1

# 恢复
python -m yuki wallet restore --keystore recovered.yukibak --name alice

# 密钥轮换
python -m yuki wallet rotate --keystore my-wallet.yukibak

# 历史记录
python -m yuki wallet history --limit 20
```
