"""Refuse URLs that do not point at a public http(s) host.

The fetchers of this tool follow whatever URL they are handed. Code that
picks URLs out of fetched pages (the imozuru tracer) must not be steered
to the local machine, the private network or a cloud metadata service,
so every such URL goes through ``is_public_http_url`` first — and the
final URL a fetch reports goes through it again afterwards.

Known limit: the check resolves the host itself; the fetch resolves it
again and may follow redirects, so redirect hops and DNS rebinding are
not pinned here (that needs a change in the shared HTTP client).
"""

from __future__ import annotations

import ipaddress
import socket
from typing import List, Tuple
from urllib.parse import urlsplit

# Metadata endpoints that are not covered by the generic range flags on
# every Python version (the classic 169.254.169.254 is link-local and is
# refused anyway; it is listed so the reason in the log names it).
_METADATA_ADDRESSES = frozenset(ipaddress.ip_address(a) for a in (
    "169.254.169.254",    # AWS / GCP / Azure / OpenStack
    "169.254.170.2",      # AWS ECS task metadata
    "100.100.100.200",    # Alibaba Cloud
    "192.0.0.192",        # Oracle Cloud
    "fd00:ec2::254",      # AWS IMDS over IPv6
))
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_SIX_TO_FOUR = ipaddress.ip_network("2002::/16")


def _embedded_ipv4(ip: ipaddress.IPv6Address) -> List[ipaddress.IPv4Address]:
    """IPv4 addresses carried inside an IPv6 address (mapped, NAT64, 6to4)."""
    out: List[ipaddress.IPv4Address] = []
    if ip.ipv4_mapped is not None:
        out.append(ip.ipv4_mapped)
    if ip in _NAT64:
        out.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    if ip in _SIX_TO_FOUR:
        out.append(ipaddress.IPv4Address((int(ip) >> 80) & 0xFFFFFFFF))
    return out


def address_block_reason(address: str) -> str:
    """Why ``address`` (an IP literal) must not be fetched; "" when public."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return "not an IP address"
    candidates = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        candidates.extend(_embedded_ipv4(ip))
    if any(cand in _METADATA_ADDRESSES for cand in candidates):
        return "cloud metadata address"
    # the carried IPv4 address first, so the reason names what it really is
    for cand in candidates[1:] + candidates[:1]:
        for flag, label in (("is_unspecified", "unspecified address"),
                            ("is_loopback", "loopback address"),
                            ("is_link_local", "link-local address"),
                            ("is_multicast", "multicast address"),
                            ("is_reserved", "reserved address"),
                            ("is_private", "private address"),
                            ("is_site_local", "site-local address")):
            if getattr(cand, flag, False):
                return label
    # An IPv4-mapped / NAT64 / 6to4 wrapper is judged by the address it
    # carries (checked above); everything else must be globally routable
    # (this also refuses shared address space such as 100.64.0.0/10).
    outer = candidates[1:] or candidates
    if any(not cand.is_global for cand in outer):
        return "not a globally routable address"
    return ""


UNRESOLVED = "host does not resolve"


def check_http_url_syntax(url: str) -> Tuple[bool, str]:
    """The part of the check that needs no DNS: http(s) only, no
    credentials, a host, no whitespace — and, when the host is written as
    an IP address, that address must be public."""
    if not isinstance(url, str) or not url.strip():
        return False, "empty URL"
    url = url.strip()
    if any(ch in url for ch in ("\r", "\n", "\t", " ", "\x00")):
        return False, "whitespace or control character in URL"
    try:
        parts = urlsplit(url)
        host = parts.hostname
        parts.port  # noqa: B018 - a bad port raises ValueError here
    except ValueError:
        return False, "malformed URL"
    if parts.scheme.lower() not in ("http", "https"):
        return False, "scheme is not http(s)"
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        return False, "credentials in URL"
    if not host:
        return False, "empty host"
    try:
        ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return True, ""
    reason = address_block_reason(host)
    return (False, reason) if reason else (True, "")


def check_public_http_url(url: str) -> Tuple[bool, str]:
    """(True, "") when ``url`` is http(s), has no credentials and every
    address its host resolves to is public; otherwise (False, reason).
    The reason is ``UNRESOLVED`` when the name could not be resolved here
    (no answer, or no local DNS at all) — that is still a refusal."""
    ok, reason = check_http_url_syntax(url)
    if not ok:
        return False, reason
    parts = urlsplit(url.strip())
    host, port = parts.hostname, parts.port
    try:
        infos = socket.getaddrinfo(host, port or (443 if parts.scheme.lower() == "https" else 80),
                                   type=socket.SOCK_STREAM)
    except (OSError, UnicodeError, ValueError):
        return False, UNRESOLVED
    addresses = [info[4][0] for info in infos if info and len(info) >= 5 and info[4]]
    if not addresses:
        return False, UNRESOLVED
    for address in addresses:
        reason = address_block_reason(str(address))
        if reason:
            return False, reason
    return True, ""


def is_public_http_url(url: str) -> bool:
    """True only for an http(s) URL without credentials whose host resolves
    exclusively to public addresses. A host that does not resolve is refused."""
    return check_public_http_url(url)[0]
