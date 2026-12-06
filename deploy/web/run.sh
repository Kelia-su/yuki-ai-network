#!/usr/bin/env bash
# Launch the dashboard with the vendored pure-python ML-DSA package.
# System python3 already provides cryptography (Debian 12 ships 38.x), which is
# enough for Ed25519, HKDF and AES-GCM.
set -euo pipefail
cd /opt/yuki-web

export PYTHONPATH="/opt/yuki-web/src:/opt/yuki-web/vendor"
export PYTHONDONTWRITEBYTECODE=1

if [ -x /opt/yuki-web/venv/bin/python ] && \
   PYTHONPATH="/opt/yuki-web/src:/opt/yuki-web/vendor" \
   /opt/yuki-web/venv/bin/python -c 'import cryptography, dilithium_py' >/dev/null 2>&1; then
    exec /opt/yuki-web/venv/bin/python /opt/yuki-web/app.py
fi

exec /usr/bin/python3 /opt/yuki-web/app.py
