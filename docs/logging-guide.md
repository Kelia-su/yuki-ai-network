# Yuki Node — Logging Guide

## UTF-8 enforcement

All Yuki scripts and the node CLI emit text that may include non-ASCII
characters. On Chinese-locale Windows the default codec is GBK, which causes
codec errors in log output. Always launch with UTF-8 forced:

```bash
# Linux / macOS
export PYTHONUTF8=1
python -m yuki.node_cli serve ...

# Windows CMD
set PYTHONUTF8=1
python scripts/start_miner.py ...

# Windows PowerShell
$env:PYTHONUTF8=1
python scripts/start_miner.py ...

# Interpreter flag (any platform)
python -X utf8 scripts/start_miner.py ...

# Windows: change active codepage for the session
chcp 65001
```

`scripts/start_miner.py` sets `PYTHONUTF8=1` automatically via
`os.environ.setdefault("PYTHONUTF8", "1")` before launching the miner
subprocess.

---

## Structured log format (node_cli serve)

`python -m yuki.node_cli serve` writes one JSON object per line to **stderr**
for every significant event. All lines share:

| Field | Type | Description |
|---|---|---|
| `event` | string | Event type (see below) |

### `event: "listening"`
Emitted once at startup.

```json
{
  "event": "listening",
  "host": "127.0.0.1",
  "port": 38025,
  "network": "yuki-testnet",
  "database": "/srv/yuki-testnet/data/testnet.db",
  "producer": "<hex pubkey>",
  "text_dispatch": true,
  "auto_block_interval": 5.0
}
```

### `event: "auto-block"`
Emitted each time the auto-block loop produces a block.

```json
{"event": "auto-block", "height": 42}
```

### Management command output
`produce-block`, `seal-window`, `advance-test-clock` etc. write their result
JSON to **stdout** (one object, then exit).

---

## Filtering and tailing logs

Pipe stderr through a JSON filter to pretty-print only structured lines:

```bash
python -m yuki.node_cli serve --data-dir /srv/yuki --text-dispatch \
    --password-env YUKI_NODE_PASSWORD \
  2>&1 | python -c "
import sys, json
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        print(json.dumps(json.loads(line), indent=2))
    except json.JSONDecodeError:
        print(line)
"
```

Watch only `auto-block` events:

```bash
... 2>&1 | python -c "
import sys, json
for line in sys.stdin:
    try:
        d = json.loads(line)
        if d.get('event') == 'auto-block':
            print(f\"height={d['height']}\")
    except json.JSONDecodeError:
        pass
"
```

Structured JSON is also emitted by `scripts/monitor_node.py` to stdout:

```bash
python scripts/monitor_node.py --url http://127.0.0.1:38025 \
  --data-dir /srv/yuki-testnet/data 2>>monitor-alerts.log | tee monitor.jsonl
```

---

## Log rotation (Linux)

Create `/etc/logrotate.d/yuki-node`:

```
/var/log/yuki/node.log {
    daily
    rotate 14
    compress
    delaycompress
    missingok
    notifempty
    copytruncate
}
```

Launch the node appending to that file:

```bash
PYTHONUTF8=1 python -m yuki.node_cli serve ... >> /var/log/yuki/node.log 2>&1 &
```

---

## Windows GBK miner log issue

The Yuki miner uses Python's default text encoding for its status lines.
On Chinese-locale Windows (default GBK), retry/error messages containing
Unicode characters (✅, ❌, Chinese characters) raise `UnicodeEncodeError`.

**Fix**: always launch the miner with `PYTHONUTF8=1`:

```bat
set PYTHONUTF8=1
python scripts/start_miner.py --url http://... --wallet wallet.yukibak ...
```

`scripts/start_miner.py` sets this automatically since version `15422f8`.
