"""P2P transport tests for the consensus prototype."""
from __future__ import annotations

import asyncio

import pytest

from yuki.consensus.p2p import (
    MAX_FRAME,
    P2PClient,
    P2PError,
    P2PServer,
    encode_frame,
    read_frame,
)


def test_frame_round_trip_and_limits():
    async def scenario():
        frame = encode_frame({"type": "PING", "value": 1})
        assert int.from_bytes(frame[:4], "big") == len(frame) - 4
        reader = asyncio.StreamReader()
        reader.feed_data(frame)
        reader.feed_eof()
        assert await read_frame(reader) == {"type": "PING", "value": 1}
        with pytest.raises(P2PError):
            encode_frame({"bad": object()})
        with pytest.raises(P2PError):
            encode_frame({"big": "x" * (MAX_FRAME + 1)})

    asyncio.run(scenario())


def test_request_response_and_broadcast():
    async def scenario():
        received = []

        async def handler(peer, message):
            received.append((peer, message))
            if message.get("type") == "PING":
                return {"type": "PONG", "nonce": message.get("nonce")}
            return None

        server = P2PServer("127.0.0.1", 0, node_id="server", handler=handler)
        await server.start()
        port = server.bound_port
        clients = [
            P2PClient("127.0.0.1", port, node_id=f"client-{i}")
            for i in range(2)
        ]
        try:
            for i, client in enumerate(clients):
                response = await client.request({"type": "PING", "nonce": i})
                assert response["type"] == "PONG" and response["nonce"] == i
            # Both clients have sent a frame, so the server has registered them.
            assert await server.broadcast({"type": "BLOCK", "height": 1}) == 2
            for client in clients:
                message = await asyncio.wait_for(client.receive(), timeout=2)
                assert message == {"type": "BLOCK", "height": 1}
            assert len(received) == 2
        finally:
            for client in clients:
                await client.close()
            await server.stop()

    asyncio.run(scenario())


def test_client_reconnects_after_peer_restart():
    async def scenario():
        async def handler(peer, message):
            return {"type": "PONG"}

        first = P2PServer("127.0.0.1", 0, node_id="first", handler=handler)
        await first.start()
        port = first.bound_port
        client = P2PClient("127.0.0.1", port, node_id="client")
        second = None
        try:
            assert (await client.request({"type": "PING"}))["type"] == "PONG"
            await first.stop()
            second = P2PServer("127.0.0.1", port, node_id="second",
                               handler=handler)
            await second.start()
            # First request may see the old EOF and reset; retry must reconnect.
            for _ in range(2):
                try:
                    response = await client.request({"type": "PING"})
                    break
                except P2PError:
                    continue
            else:
                raise AssertionError("client did not reconnect")
            assert response["type"] == "PONG"
        finally:
            await client.close()
            if second is not None:
                await second.stop()
            await first.stop()

    asyncio.run(scenario())


def test_malformed_frame_is_rejected():
    async def scenario():
        reader = asyncio.StreamReader()
        reader.feed_data((0).to_bytes(4, "big"))
        reader.feed_eof()
        with pytest.raises(P2PError):
            await read_frame(reader)

        reader = asyncio.StreamReader()
        reader.feed_data((MAX_FRAME + 1).to_bytes(4, "big"))
        reader.feed_eof()
        with pytest.raises(P2PError):
            await read_frame(reader)

    asyncio.run(scenario())
