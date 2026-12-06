"""SSH helper that never carries credentials.

Credentials come from the environment, host keys are verified, and unknown
hosts are rejected.  Nothing in this file names a machine, an account or a
password, so the repository can stay public.

    YUKI_101_HOST=... YUKI_101_USER=... YUKI_101_PASSWORD=...
    YUKI_154_HOST=... YUKI_154_USER=... YUKI_154_PASSWORD=...

The first time a host is used, add its key to known_hosts:

    ssh-keyscan -H <host> >> ~/.ssh/known_hosts
"""

from __future__ import annotations

import os

import paramiko


class RemoteError(RuntimeError):
    pass


def connect(machine: str, *, timeout: int = 15) -> paramiko.SSHClient:
    prefix = f"YUKI_{machine.upper()}_"
    host = os.environ.get(prefix + "HOST")
    user = os.environ.get(prefix + "USER")
    password = os.environ.get(prefix + "PASSWORD")
    key_file = os.environ.get(prefix + "KEY")

    if not host or not user:
        raise RemoteError(
            f"set {prefix}HOST and {prefix}USER (and {prefix}PASSWORD or {prefix}KEY)"
        )
    if not password and not key_file:
        raise RemoteError(f"set {prefix}PASSWORD or {prefix}KEY")

    client = paramiko.SSHClient()
    # Known hosts only: an unknown key is a hard failure, not a prompt.
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect(
            host,
            username=user,
            password=password,
            key_filename=key_file,
            timeout=timeout,
            allow_agent=False,
            look_for_keys=False,
        )
    except paramiko.SSHException as exc:
        raise RemoteError(
            f"could not connect to {machine}: {exc}. "
            f"If the host key is unknown, run: ssh-keyscan -H {host} >> ~/.ssh/known_hosts"
        ) from exc
    return client
