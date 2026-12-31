import socket

from wyoming_easy_tts.discovery import register_zeroconf


class FakeServer:
    host = "0.0.0.0"
    port = 10203


async def test_register_zeroconf_advertises_tcp_server(monkeypatch):
    registered = {}

    class FakeServiceInfo:
        def __init__(self, service_type, name, addresses, port):
            registered["name"] = name
            registered["port"] = port
            registered["addresses"] = addresses

    class FakeZeroconf:
        def __init__(self, ip_version=None):
            pass

        async def async_register_service(self, service_info):
            registered["registered"] = True

        async def async_close(self):
            pass

    monkeypatch.setattr("zeroconf.asyncio.AsyncServiceInfo", FakeServiceInfo)
    monkeypatch.setattr("zeroconf.asyncio.AsyncZeroconf", FakeZeroconf)

    result = await register_zeroconf(True, "test-tts", FakeServer())

    assert result is not None
    assert registered["name"] == "test-tts._wyoming._tcp.local."
    assert registered["port"] == 10203
    assert registered["registered"] is True


async def test_register_zeroconf_can_be_disabled():
    assert await register_zeroconf(False, "test-tts", FakeServer()) is None


async def test_register_zeroconf_resolves_hostname_bind_addresses(monkeypatch):
    registered = {}

    class FakeServiceInfo:
        def __init__(self, service_type, name, addresses, port):
            registered["addresses"] = addresses

    class FakeZeroconf:
        def __init__(self, ip_version=None):
            pass

        async def async_register_service(self, service_info):
            pass

        async def async_close(self):
            pass

    def fake_getaddrinfo(host, port, type):
        assert host == "localhost"
        assert port == 10203
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 10203))]

    class HostnameServer(FakeServer):
        host = "localhost"

    monkeypatch.setattr("wyoming_easy_tts.discovery.socket.getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr("zeroconf.asyncio.AsyncServiceInfo", FakeServiceInfo)
    monkeypatch.setattr("zeroconf.asyncio.AsyncZeroconf", FakeZeroconf)

    await register_zeroconf(True, "test-tts", HostnameServer())

    assert registered["addresses"] == [socket.inet_pton(socket.AF_INET, "127.0.0.1")]
