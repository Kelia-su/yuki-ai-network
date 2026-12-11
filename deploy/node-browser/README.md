# Yuki node browser

Read-only browser over a live NativeNode SQLite database. It opens the database
with `mode=ro` and `PRAGMA query_only=ON`; it never registers accounts, submits
transactions, or advances the node.

## Run

```bash
python deploy/node-browser/app.py \
  --db /var/lib/yuki/node.db \
  --host 127.0.0.1 --port 8020
```

Endpoints:

```text
/                         HTML overview
/api/overview             height, day, accounts, replica/referee/beacon counts
/api/block/<height>       canonical block
/api/replica/<coordinate> group, slots, referee attestations
```

## systemd

Install the repository at `/opt/yuki` and the database at
`/var/lib/yuki/node.db`, then:

```bash
sudo cp deploy/node-browser/yuki-node-browser.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now yuki-node-browser
```

The unit is read-only for the database path and binds to localhost. Put a TLS
reverse proxy in front if it is exposed remotely.

## Docker

```bash
docker build -t yuki-node-browser deploy/node-browser
docker run --rm -p 127.0.0.1:8020:8020 \
  -v /var/lib/yuki:/data:ro yuki-node-browser \
  --db /data/node.db --host 0.0.0.0
```

## Limits

The browser shows node state, not consensus truth. A stale database, a
single-producer node, or a copy not checked against the canonical chain tip is
not proof of network finality.
