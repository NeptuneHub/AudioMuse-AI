# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""SSRF guard and HTTPS trust for user-supplied outbound URLs.

Vets URLs before the application makes outbound HTTP requests on their behalf,
rejecting non-http(s) schemes and hosts that resolve into blocked special-use
address ranges. Note: loopback and private (RFC 1918) addresses are NOT rejected
here; callers needing those blocked must add their own check.

Main Features:
* ``validate_outbound_url`` checks scheme, resolves the host, and inspects every IP.
* Blocks link-local, multicast, reserved, and unspecified resolved addresses.
* ``outbound_tls_context`` trusts the system certificates plus the certifi bundle:
  a native build looks for the system ones at a path of the build machine, which
  may not exist on the user's computer (issue #1093).
"""

import ipaddress
import socket
import ssl
from urllib.parse import urlparse

import certifi


def outbound_tls_context():
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    return context


def validate_outbound_url(url):
    if not url:
        return False, 'URL is required'
    try:
        parsed = urlparse(str(url))
    except Exception:
        return False, 'Invalid URL'
    if parsed.scheme not in ('http', 'https'):
        return False, 'Only http and https URLs are supported'
    host = parsed.hostname
    if not host:
        return False, 'URL host is required'
    try:
        port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    except ValueError:
        return False, 'Invalid URL port'
    addresses, reason = resolve_outbound_addresses(host, port)
    return addresses is not None, reason


def resolve_outbound_addresses(host, port):
    """Resolve once and validate every address before any connection attempt."""
    try:
        addrinfo = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except Exception:
        return None, 'Could not resolve host'
    if not addrinfo:
        return None, 'Could not resolve host'
    for entry in addrinfo:
        try:
            ip_obj = ipaddress.ip_address(entry[4][0])
        except ValueError:
            return None, 'Resolved host to invalid IP'
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
            ip_obj = ip_obj.ipv4_mapped
        if (
            ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            return None, 'Target host resolves to a disallowed IP address'
    return addrinfo, None
