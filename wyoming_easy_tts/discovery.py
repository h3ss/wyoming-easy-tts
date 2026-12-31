"""mDNS advertisement for Wyoming TCP servers."""

import asyncio
import logging
import socket

_LOGGER = logging.getLogger(__name__)


def _interface_host(family):
    """Return a local numeric address when multicast probing is unavailable."""
    import ipaddress

    import ifaddr

    candidates = []
    for adapter in ifaddr.get_adapters():
        for addr in adapter.ips:
            if family == socket.AF_INET6 and not addr.is_IPv6:
                continue
            if family == socket.AF_INET and not addr.is_IPv4:
                continue
            raw = addr.ip[0] if isinstance(addr.ip, tuple) else addr.ip
            host = str(raw).split("%", 1)[0]
            try:
                ip = ipaddress.ip_address(host)
            except ValueError:
                continue
            if not ip.is_unspecified:
                candidates.append((ip.is_loopback, host))

    if candidates:
        candidates.sort(key=lambda candidate: candidate[0])
        return candidates[0][1]
    return "::1" if family == socket.AF_INET6 else "127.0.0.1"


def _zeroconf_host(host, family=None):
    """Return an address to advertise, detecting one for a wildcard listener."""
    if host:
        host = host.split("%", 1)[0]
    if family is None:
        family = socket.AF_INET6 if host and ":" in host else socket.AF_INET
    if host and host not in {"", "0.0.0.0", "::"}:
        return host

    multicast = "ff02::fb" if family == socket.AF_INET6 else "224.0.0.251"
    try:
        test_sock = socket.socket(family, socket.SOCK_DGRAM)
        try:
            test_sock.setblocking(False)
            test_sock.connect((multicast, 5353 if family == socket.AF_INET6 else 1))
            return test_sock.getsockname()[0]
        finally:
            test_sock.close()
    except OSError:
        return _interface_host(family)


def _zeroconf_endpoints(server, listener=None):
    """Return addresses and families grouped by actual bound port."""
    if listener is None:
        listener = getattr(server, "_server", None)
    sockets = getattr(listener, "sockets", None)
    if sockets:
        entries = []
        for bound_socket in sockets:
            sockaddr = bound_socket.getsockname()
            host = sockaddr[0]
            family = getattr(bound_socket, "family", None) or (
                socket.AF_INET6 if ":" in host else socket.AF_INET
            )
            entries.append((family, sockaddr))
    else:
        host = server.host or "0.0.0.0"
        entries = [
            (family, sockaddr)
            for family, _, _, _, sockaddr in socket.getaddrinfo(
                host, server.port, type=socket.SOCK_STREAM
            )
        ]

    grouped = {}
    for family, sockaddr in entries:
        host = _zeroconf_host(sockaddr[0], family)
        address = socket.inet_pton(family, host)
        port = sockaddr[1]
        endpoint = grouped.setdefault(port, {"addresses": [], "families": set()})
        if address not in endpoint["addresses"]:
            endpoint["addresses"].append(address)
        endpoint["families"].add(family)

    return [
        (port, endpoint["addresses"], endpoint["families"])
        for port, endpoint in grouped.items()
    ]


async def register_zeroconf(enabled: bool, name: str, server, listener=None):
    """Advertise a TCP Wyoming server when discovery is enabled."""
    if not enabled:
        return None
    if not hasattr(server, "host") or not hasattr(server, "port"):
        _LOGGER.debug("Zeroconf discovery requires a TCP Wyoming server")
        return None

    zeroconf = None
    try:
        from zeroconf import IPVersion
        from zeroconf.asyncio import AsyncServiceInfo, AsyncZeroconf

        endpoints = _zeroconf_endpoints(server, listener)
        if not endpoints:
            raise ValueError("no bound addresses available for Zeroconf")
        families = set().union(*(endpoint[2] for endpoint in endpoints))
        if families == {socket.AF_INET6}:
            ip_version = IPVersion.V6Only
        elif families == {socket.AF_INET}:
            ip_version = IPVersion.V4Only
        else:
            ip_version = IPVersion.All
        zeroconf = AsyncZeroconf(ip_version=ip_version)
        for index, (port, addresses, _) in enumerate(endpoints):
            service_name = name if index == 0 else f"{name}-{index + 1}"
            service_info = AsyncServiceInfo(
                "_wyoming._tcp.local.",
                f"{service_name}._wyoming._tcp.local.",
                addresses=addresses,
                port=port,
            )
            await zeroconf.async_register_service(service_info)
    except asyncio.CancelledError:
        if zeroconf is not None:
            try:
                await zeroconf.async_close()
            except Exception as close_exc:
                _LOGGER.warning("Zeroconf discovery cleanup failed: %s", close_exc)
        raise
    except Exception as exc:
        if zeroconf is not None:
            try:
                await zeroconf.async_close()
            except Exception as close_exc:
                _LOGGER.warning("Zeroconf discovery cleanup failed: %s", close_exc)
        _LOGGER.warning("Zeroconf discovery could not start: %s", exc)
        return None

    _LOGGER.info(
        "Zeroconf discovery advertised as %s on port(s) %s",
        name,
        ", ".join(str(endpoint[0]) for endpoint in endpoints),
    )
    return zeroconf
