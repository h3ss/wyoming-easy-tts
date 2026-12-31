"""TCP listener helpers with automatic port fallback."""

import asyncio
import errno


async def find_available_port(host: str, preferred_port: int) -> int:
    """Return the preferred port, or an ephemeral port when it is occupied."""
    if preferred_port == 0:
        listener = await asyncio.start_server(lambda reader, writer: None, host, 0)
        try:
            return listener.sockets[0].getsockname()[1]
        finally:
            listener.close()
            await listener.wait_closed()

    try:
        listener = await asyncio.start_server(lambda reader, writer: None, host, preferred_port)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        listener = await asyncio.start_server(lambda reader, writer: None, host, 0)
    try:
        return listener.sockets[0].getsockname()[1]
    finally:
        listener.close()
        await listener.wait_closed()


async def start_tcp_server(server, handler_factory, auto_port: bool = False):
    """Bind the actual Wyoming listener and return its asyncio server."""
    try:
        await server.start(handler_factory)
    except OSError as exc:
        if not auto_port or exc.errno != errno.EADDRINUSE:
            raise
        server.port = 0
        await server.start(handler_factory)

    listener = server._server
    server.port = listener.sockets[0].getsockname()[1]
    return listener


async def serve_tcp_server(server, listener) -> None:
    """Serve an already-bound TCP listener with Wyoming's stop-signal behavior."""
    server._register_stop_signal()
    try:
        await listener.serve_forever()
    except asyncio.CancelledError:
        if not server._stop_requested:
            raise
    finally:
        server._unregister_stop_signal()
