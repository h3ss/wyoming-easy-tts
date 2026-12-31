import asyncio

from wyoming.server import AsyncTcpServer

from wyoming_easy_tts.ports import start_tcp_server


async def _start_server(port=0):
    return await asyncio.start_server(lambda reader, writer: None, "127.0.0.1", port)


async def test_start_tcp_server_falls_back_to_a_free_port():
    blocker = await _start_server()
    preferred = blocker.sockets[0].getsockname()[1]
    server = AsyncTcpServer("127.0.0.1", preferred)
    listener = None
    try:
        listener = await start_tcp_server(server, lambda reader, writer: None, True)

        assert server.port != preferred
        assert listener.sockets[0].getsockname()[1] == server.port
    finally:
        if listener is not None:
            listener.close()
            await listener.wait_closed()
        blocker.close()
        await blocker.wait_closed()
