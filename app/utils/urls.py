import ipaddress
import socket
from urllib.parse import urlparse


class UnsafeUrlError(ValueError):
    """A user-supplied URL points somewhere the server must not connect to."""


def _is_private(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_reserved
        or address.is_multicast
        or address.is_unspecified
    )


def check_outbound_url(url: str, *, allow_private: bool) -> None:
    """Reject URLs the server should not call on a user's behalf.

    Only http(s) is allowed. Unless `allow_private` is set, hosts that are (or
    resolve to) loopback, private, or link-local addresses are rejected, so a
    chat's LLM or MCP endpoint can't be pointed at internal services such as
    cloud metadata. A host that doesn't resolve is let through: the connection
    fails on its own.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise UnsafeUrlError(f"URL must use http or https: {url!r}")
    host = parsed.hostname
    if not host:
        raise UnsafeUrlError(f"URL has no host: {url!r}")
    if allow_private:
        return

    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
            raise UnsafeUrlError(f"URL points at a private host: {url!r}") from None
        try:
            infos = socket.getaddrinfo(host, None)
        except (socket.gaierror, UnicodeError):
            return
        addresses = [ipaddress.ip_address(info[4][0].split("%")[0]) for info in infos]

    if any(_is_private(address) for address in addresses):
        raise UnsafeUrlError(f"URL points at a private network address: {url!r}")
