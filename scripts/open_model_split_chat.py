"""Three-stage inference for TinyLlama-1.1B-Chat-v1.0.

This is an experimental inference path, separate from the Genesis trial.  The
three stages are:

* front: token/position embedding and layers 0..7
* middle: layers 8..14
* back: layers 15..21, final norm and lm_head

By default the client resends the full sequence. With --kv-cache on chat,
each stage retains its own attention cache for one connection. Use
--compress-hidden on sending stages for lossless FP16 prefill compression.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import socket
import struct
import sys
import time
import zlib
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "yuki-open-model-split/v1"
FRAME_LIMIT = 32 * 1024 * 1024
FRAME_HEADER_LIMIT = 64 * 1024
MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
LAYERS = 22
FRONT_END = 8
MIDDLE_END = 15
STAGES = {"front": (0, FRONT_END), "middle": (FRONT_END, MIDDLE_END), "back": (MIDDLE_END, LAYERS)}


class LatencySocket:
    """Add a deterministic one-way delay before each protocol frame."""

    def __init__(self, connection: socket.socket, delay_ms: float = 0) -> None:
        self._connection = connection
        self.delay_seconds = max(0.0, delay_ms / 1000.0)
        self.delay_ms = max(0.0, delay_ms)
        self.frames_sent = 0
        self.bytes_sent = 0
        self.hidden_raw_bytes = 0
        self.hidden_sent_bytes = 0
        self.delay_seconds_applied = 0.0

    def sendall(self, data: bytes) -> None:
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
            self.delay_seconds_applied += self.delay_seconds
        self.frames_sent += 1
        self.bytes_sent += len(data)
        self._connection.sendall(data)

    def recv(self, size: int) -> bytes:
        return self._connection.recv(size)

    def settimeout(self, value: float) -> None:
        self._connection.settimeout(value)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def _latency_socket(connection: socket.socket, args) -> LatencySocket:
    return LatencySocket(connection, args.delay_ms)


def _read_exact(connection: socket.socket, size: int) -> bytes:
    if size < 0 or size > FRAME_LIMIT:
        raise ValueError("frame is too large")
    data = bytearray()
    while len(data) < size:
        chunk = connection.recv(size - len(data))
        if not chunk:
            raise ConnectionError("peer closed the split chat connection")
        data.extend(chunk)
    return bytes(data)


def _send(connection: socket.socket, header: dict[str, Any], payload: bytes = b"") -> None:
    if len(payload) > FRAME_LIMIT:
        raise ValueError("payload is too large")
    envelope = dict(header, protocol=PROTOCOL, payload_bytes=len(payload),
                    payload_sha256=hashlib.sha256(payload).hexdigest())
    encoded = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("ascii")
    if len(encoded) > FRAME_HEADER_LIMIT:
        raise ValueError("frame header is too large")
    connection.sendall(struct.pack("!I", len(encoded)) + encoded + payload)


def _receive(connection: socket.socket) -> tuple[dict[str, Any], bytes]:
    header_size = struct.unpack("!I", _read_exact(connection, 4))[0]
    if header_size > FRAME_HEADER_LIMIT:
        raise ValueError("frame header is too large")
    header = json.loads(_read_exact(connection, header_size))
    if header.get("protocol") != PROTOCOL:
        raise ValueError("unsupported split chat protocol")
    size = header.get("payload_bytes")
    if type(size) is not int or not 0 <= size <= FRAME_LIMIT:
        raise ValueError("invalid payload size")
    payload = _read_exact(connection, size)
    if hashlib.sha256(payload).hexdigest() != header.get("payload_sha256"):
        raise ValueError("payload digest mismatch")
    return header, payload


def _token(args) -> bytes:
    if not args.token_file:
        raise ValueError("--token-file is required")
    token = Path(args.token_file).read_bytes().strip()
    if len(token) < 16:
        raise ValueError("token must contain at least 16 bytes")
    return token


def _authenticate_server(connection: socket.socket, token: bytes) -> None:
    nonce = secrets.token_bytes(32)
    _send(connection, {"kind": "challenge", "nonce": nonce.hex()})
    header, _ = _receive(connection)
    expected = hmac.new(token, nonce, hashlib.sha256).hexdigest()
    if header.get("kind") != "auth" or not hmac.compare_digest(header.get("proof", ""), expected):
        raise PermissionError("split chat authentication failed")


def _authenticate_client(connection: socket.socket, token: bytes) -> None:
    header, _ = _receive(connection)
    nonce = bytes.fromhex(header["nonce"])
    proof = hmac.new(token, nonce, hashlib.sha256).hexdigest()
    _send(connection, {"kind": "auth", "proof": proof})


def split_weights(path: Path) -> int:
    from safetensors.torch import load_file, save_file

    weights = load_file(path / "model.safetensors")
    for role, (start, stop) in STAGES.items():
        shard = {}
        for index in range(start, stop):
            prefix = f"model.layers.{index}."
            for key in list(weights):
                if key.startswith(prefix):
                    shard[f"model.layers.{index - start}.{key[len(prefix):]}"] = weights.pop(key)
        if role == "front":
            shard["model.embed_tokens.weight"] = weights.pop("model.embed_tokens.weight")
        if role == "back":
            for key in ("model.norm.weight", "lm_head.weight"):
                shard[key] = weights.pop(key)
        save_file(shard, path / f"{role}.safetensors")
        print(role, len(shard), sum(value.numel() for value in shard.values()), flush=True)
    if weights:
        raise ValueError(f"unexpected weights: {list(weights)}")
    return 0


def _load_model(model_dir: str, role: str, device: str):
    from safetensors.torch import load_file
    from transformers import LlamaConfig, LlamaForCausalLM

    path = Path(model_dir).resolve()
    config = LlamaConfig.from_pretrained(path, local_files_only=True)
    if (config.num_hidden_layers, config.hidden_size, config.vocab_size) != (LAYERS, 2048, 32000):
        raise ValueError("expected TinyLlama's 22-layer Llama architecture")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    if role == "full":
        return LlamaForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=dtype,
                                               use_safetensors=True).to(device).eval()
    start, stop = STAGES[role]
    config.num_hidden_layers = stop - start
    model = LlamaForCausalLM(config)
    if role != "front":
        del model.model.embed_tokens
    if role != "back":
        del model.lm_head
        model.model.norm = torch.nn.Identity()
    model.load_state_dict(load_file(path / f"{role}.safetensors"), strict=True, assign=True)
    model.to(dtype=dtype)
    return model.to(device).eval()


def _hidden(payload: bytes, shape: list[int], device: str) -> torch.Tensor:
    if len(shape) != 3 or shape[0] != 1 or shape[2] <= 0:
        raise ValueError("invalid hidden shape")
    dtype = torch.float16 if len(payload) == shape[0] * shape[1] * shape[2] * 2 else torch.float32
    expected = shape[0] * shape[1] * shape[2] * torch.tensor([], dtype=dtype).element_size()
    if len(payload) != expected:
        raise ValueError("hidden payload size does not match shape")
    return torch.frombuffer(bytearray(payload), dtype=dtype).reshape(shape).to(device)


@torch.inference_mode()
def _stage_step(model, role, inputs, use_cache, cache):
    argument = 'input_ids' if role == 'front' else 'inputs_embeds'
    result = model.model(**{argument: inputs}, use_cache=use_cache, past_key_values=cache, return_dict=True)
    hidden = result.last_hidden_state
    if role == 'back':
        hidden = model.lm_head(hidden[:, -1, :]).argmax(dim=-1)
    if use_cache and result.past_key_values is None:
        raise RuntimeError('stage did not return a KV cache')
    return hidden, result.past_key_values


def _device(args) -> str:
    return args.device if args.device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu")


def _connect_next(args, token: bytes) -> socket.socket:
    if not args.next_host:
        raise ValueError("stage relay requires --next-host")
    connection = _latency_socket(socket.create_connection((args.next_host, args.next_port), timeout=args.io_timeout), args)
    connection.settimeout(args.io_timeout)
    _authenticate_client(connection, token)
    return connection


def _unpack_hidden(header: dict[str, Any], payload: bytes, device: str) -> torch.Tensor:
    shape = header['shape']
    if header['kind'] == 'hidden':
        return _hidden(payload, shape, device)
    if header['kind'] != 'hidden-zlib16' or header.get('dtype') != 'float16':
        raise ValueError('unknown hidden encoding')
    if (len(shape) != 3 or shape[0] != 1 or shape[2] != 2048
            or type(shape[1]) is not int or not 1 <= shape[1] <= 2048):
        raise ValueError('invalid compressed hidden shape')
    size = shape[1] * 2048 * 2
    decoder = zlib.decompressobj()
    try:
        planes = decoder.decompress(payload, size + 1)
    except zlib.error as exc:
        raise ValueError('invalid compressed hidden data') from exc
    if len(planes) != size or not decoder.eof or decoder.unused_data:
        raise ValueError('compressed hidden size mismatch')
    raw = bytearray(size)
    raw[::2], raw[1::2] = planes[:size // 2], planes[size // 2:]
    return torch.frombuffer(raw, dtype=torch.float16).reshape(shape).to(device)


def _send_hidden(connection: LatencySocket, hidden: torch.Tensor, compress: bool = False, cached: bool = False) -> None:
    hidden = hidden.detach().to("cpu").contiguous()
    payload = hidden.numpy().tobytes()
    kind = 'hidden'
    connection.hidden_raw_bytes += len(payload)
    if compress and hidden.dtype == torch.float16 and hidden.shape[1] > 1:
        packed = zlib.compress(payload[::2] + payload[1::2], level=1)
        if len(packed) < len(payload):
            payload, kind = packed, 'hidden-zlib16'
    connection.hidden_sent_bytes += len(payload)
    _send(connection, {"kind": 'kv-' + kind if cached else kind, "shape": list(hidden.shape),
                       "dtype": str(hidden.dtype).split('.')[-1]}, payload)


def _send_tokens(connection, input_ids, cached: bool, first: bool) -> None:
    ids = input_ids[:, -1:] if cached and not first else input_ids
    _send(connection, dict(kind='kv-tokens' if cached else 'tokens', shape=list(ids.shape), dtype='int64'),
          ids.contiguous().numpy().tobytes())


def _receive_next(connection: socket.socket) -> int:
    header, _ = _receive(connection)
    if header.get("kind") != "next":
        raise ValueError("expected next-token response")
    next_id = header.get("next_id")
    if type(next_id) is not int or not 0 <= next_id < 32000:
        raise ValueError("invalid next-token response")
    return next_id


def run_stage(args) -> int:
    device = _device(args)
    compress = getattr(args, 'compress_hidden', False)
    model = _load_model(args.model_dir, args.stage, device)
    token = _token(args)
    with socket.create_server((args.listen_host, args.port), backlog=1) as listener:
        print(json.dumps({"status": "ready", "role": args.stage, "device": device,
                  "parameters": sum(param.numel() for param in model.parameters())}), flush=True)
        listener.settimeout(args.accept_timeout)
        accepted, address = listener.accept()
        connection = _latency_socket(accepted, args)
        with connection:
            connection.settimeout(args.io_timeout)
            _authenticate_server(connection, token)
            next_connection = None
            if args.stage in {"front", "middle"}:
                next_connection = _connect_next(args, token)
            cache = None
            cached = None
            context = 0
            while True:
                header, payload = _receive(connection)
                if header.get("kind") == "close":
                    if next_connection is not None:
                        _send(next_connection, {"kind": "close"})
                    break
                use_cache = header['kind'].startswith('kv-')
                if cached is not None and cached != use_cache:
                    raise ValueError('cannot change cache mode within a connection')
                cached = use_cache
                header['kind'] = header['kind'].removeprefix('kv-')
                shape = header['shape']
                if not isinstance(shape, list) or len(shape) < 2 or type(shape[1]) is not int:
                    raise ValueError('invalid stage input shape')
                length = shape[1]
                if not 1 <= length <= 2048 - context or (context and length != 1):
                    raise ValueError('invalid stage context length')
                if args.stage == 'front':
                    if header['kind'] != 'tokens' or shape != [1, length] or len(payload) != length * 8:
                        raise ValueError("front expected token frame")
                    inputs = torch.frombuffer(bytearray(payload), dtype=torch.int64).reshape(shape).to(device)
                else:
                    if shape != [1, length, 2048]:
                        raise ValueError('invalid hidden shape')
                    inputs = _unpack_hidden(header, payload, device)
                output, cache = _stage_step(model, args.stage, inputs, cached, cache)
                if cached:
                    context += length
                if next_connection is not None:
                    _send_hidden(next_connection, output, compress, cached)
                    next_id = _receive_next(next_connection)
                else:
                    next_id = int(output.item())
                _send(connection, {'kind': 'next', 'next_id': next_id})
            if next_connection is not None:
                next_connection.close()
        print(json.dumps({"status": "ok", "role": args.stage, "peer": address[0],
                  "device": device, "delay_ms": args.delay_ms,
                  "kv_cache": cached, "compress_hidden": compress,
                  "reply_bytes": connection.bytes_sent,
                  "downstream_bytes": next_connection.bytes_sent if next_connection else 0,
                  "hidden_raw_bytes": next_connection.hidden_raw_bytes if next_connection else 0,
                  "hidden_sent_bytes": next_connection.hidden_sent_bytes if next_connection else 0,
                  "frames_sent": connection.frames_sent,
                  "delay_seconds": connection.delay_seconds_applied}))
    return 0


def run_chat(args) -> int:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("install transformers and safetensors before starting chat") from exc
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    messages = [{"role": "system", "content": "You are a concise helpful assistant."},
                {"role": "user", "content": args.prompt}]
    input_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
    if args.max_new_tokens < 1 or input_ids.shape[1] + args.max_new_tokens > 2048:
        raise ValueError("invalid token budget for TinyLlama's 2048-token context")
    generated: list[int] = []
    connection = None
    if args.role == "full":
        device = _device(args)
        model = _load_model(args.model_dir, "full", device)
        input_ids = input_ids.to(device)
    else:
        token = _token(args)
        connection = _latency_socket(socket.create_connection((args.front_host, args.port), timeout=args.io_timeout), args)
    try:
        if connection is not None:
            _authenticate_client(connection, token)
        started = time.perf_counter()
        for _ in range(args.max_new_tokens):
            if connection is None:
                with torch.inference_mode():
                    logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits
                    next_id = int(logits[0, -1].argmax().item())
            else:
                _send_tokens(connection, input_ids, args.kv_cache, not generated)
                next_id = _receive_next(connection)
            generated.append(next_id)
            input_ids = torch.cat((input_ids, input_ids.new_tensor([[next_id]])), dim=1)
            if next_id == tokenizer.eos_token_id:
                break
        elapsed = time.perf_counter() - started
        if connection is not None:
            _send(connection, {"kind": "close"})
    finally:
        if connection is not None:
            connection.close()
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    if args.output:
        result = dict(model=MODEL_ID, mode=args.role, prompt=args.prompt, answer=answer,
                  tokens=generated, seconds=elapsed, tokens_per_second=len(generated) / elapsed,
                  delay_ms=args.delay_ms, client_frames_sent=connection.frames_sent if connection else 0,
                  client_delay_seconds=connection.delay_seconds_applied if connection else 0.0)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(answer)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("stage", "chat", "split", "full"))
    parser.add_argument("--stage", choices=("front", "middle", "back"))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--token-file")
    parser.add_argument("--deps-dir")
    parser.add_argument("--output")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--front-host", "--back-host", default="127.0.0.1")
    parser.add_argument("--next-host", default=None)
    parser.add_argument("--next-port", type=int, default=18602)
    parser.add_argument("--port", type=int, default=18601)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--compress-hidden", action="store_true", help="losslessly compress multi-token FP16 stage transfers")
    parser.add_argument("--kv-cache", action="store_true", help="chat: send only new tokens after the initial prompt")
    parser.add_argument("--prompt", default="Hello, who are you?")
    parser.add_argument("--accept-timeout", type=float, default=600)
    parser.add_argument("--io-timeout", type=float, default=120)
    parser.add_argument("--delay-ms", type=float, default=0,
                        help="one-way delay before each outgoing protocol frame")
    args = parser.parse_args(argv)
    if args.kv_cache and args.role != 'chat':
        parser.error('--kv-cache is set on the chat client only')
    if args.compress_hidden and (args.role != 'stage' or args.stage == 'back'):
        parser.error('--compress-hidden is set on front and middle stages only')
    if args.deps_dir:
        sys.path.insert(0, str(Path(args.deps_dir).resolve()))
    if args.role == "split":
        return split_weights(Path(args.model_dir))
    if args.role in {"stage", "chat"} and not args.token_file:
        parser.error("stage and chat require --token-file")
    if args.role == "stage" and not args.stage:
        parser.error("stage requires --stage front, middle or back")
    if args.role in {"chat", "full"}:
        return run_chat(args)
    return run_stage(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ConnectionError, OSError, PermissionError, RuntimeError, ValueError, KeyError) as exc:
        print(f"split chat failed: {exc}", file=sys.stderr)
        raise SystemExit(1)