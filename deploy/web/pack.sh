#!/usr/bin/env bash
# Build the tarball that install.sh expects, from this repository layout.
#
#   deploy/web/pack.sh  ->  deploy/web/payload.tar.gz
#
# The tarball contains the dashboard, the systemd unit and a copy of src/yuki,
# so the server needs no pip and no package index access.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

cp "$here/app.py" "$here/run.sh" "$here/yuki-web.service" \
   "$here/requirements.txt" "$here/snapshot.json" "$work/"
mkdir -p "$work/src"
cp -r "$root/src/yuki" "$work/src/yuki"

tar czf "$here/payload.tar.gz" -C "$work" .
echo "wrote $here/payload.tar.gz ($(du -h "$here/payload.tar.gz" | cut -f1))"
