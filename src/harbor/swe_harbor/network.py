"""Agent-phase network allowlist policy validation and mandatory pre-agent preflight probes.

Security invariants:
- Verifier environments are ALWAYS strictly offline (`no-network`).
- Agent environments default to `no-network`. Opt-in `allowlist` mode permits ONLY explicit
  exact hosts/IPs/narrow CIDRs (never wildcards, never code hosts, package registries,
  search engines, or cloud metadata / IPv4-mapped / tunnelled loopback addresses).
- Before any agent process runs under `allowlist`, a live preflight probe executes inside
  the agent container BEFORE any agent bundle is installed, proving:
    1. Non-allowlisted public targets (TLS `:443` and plaintext HTTP `:80`) are blocked
       at TLS/application level (accounting for transparent SNI proxy accept-then-close).
    2. Every configured allowlisted endpoint (or default TLS target) is actually reachable.
"""

from __future__ import annotations

import ipaddress
import json
import re
from collections.abc import Sequence
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

from harbor.swe_harbor.errors import TrustedConfigError

DEFAULT_EGRESS_SIDECAR_IMAGE = "harbor-prebuilt:harbor-docker-egress-control-sidecar"

AgentNetworkMode = Literal["no-network", "allowlist"]

# Exact domains (and all of their subdomains) forbidden from agent allowlists to prevent
# repository lookup, benchmark leakage, dependency downloads, and web search cheating.
BLOCKED_ALLOWLIST_DOMAINS: frozenset[str] = frozenset(
    {
        # Code hosting, docs, datasets, and container registries
        "github.com",
        "github.io",
        "githubusercontent.com",
        "githubassets.com",
        "gitlab.com",
        "bitbucket.org",
        "codeberg.org",
        "gitee.com",
        "sourceforge.net",
        "huggingface.co",
        "hf.co",
        "docker.io",
        "ghcr.io",
        "readthedocs.io",
        "readthedocs.org",
        "kaggle.com",
        "arxiv.org",
        "wikipedia.org",
        "archive.org",
        # Package registries
        "pypi.org",
        "pythonhosted.org",
        "anaconda.org",
        "npmjs.org",
        "npmjs.com",
        "yarnpkg.com",
        "crates.io",
        "pkg.go.dev",
        "golang.org",
        "proxy.golang.org",
        "sum.golang.org",
        "rubygems.org",
        "nuget.org",
        "packagist.org",
        "maven.org",
        "repo1.maven.org",
        # Search engines & Q&A
        "google.com",
        "bing.com",
        "duckduckgo.com",
        "baidu.com",
        "yahoo.com",
        "yandex.com",
        "stackoverflow.com",
        "stackexchange.com",
        "reddit.com",
        # Cloud metadata & loopback hostnames
        "metadata.google.internal",
        "metadata.goog",
        "instance-data.ec2.internal",
        "localhost",
    }
)

# Non-link-local cloud metadata & IPv6 transition/embedded prefixes blocked unconditionally.
_BLOCKED_IP_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("100.100.100.200/32"),  # Alibaba Cloud ECS metadata
    ipaddress.ip_network("192.0.0.192/32"),  # Oracle Cloud metadata
    ipaddress.ip_network("fd00:ec2::254/128"),  # AWS EC2 IPv6 IMDS
    ipaddress.ip_network("::ffff:0:0/96"),  # IPv4-mapped IPv6
    ipaddress.ip_network("64:ff9b::/96"),  # NAT64 well-known prefix
    ipaddress.ip_network("64:ff9b:1::/48"),  # NAT64 local-use prefix
    ipaddress.ip_network("2002::/16"),  # 6to4
    ipaddress.ip_network("2001::/32"),  # Teredo
)

_HOSTNAME_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_HOST_DOCKER_INTERNAL = "host.docker.internal"

# Negative control targets (both TLS :443 and plaintext HTTP :80) probed inside the container.
DEFAULT_NEGATIVE_PROBES: tuple[tuple[str, int, str], ...] = (
    ("github.com", 443, "tls"),
    ("1.1.1.1", 443, "tls"),
    ("github.com", 80, "http"),
    ("1.1.1.1", 80, "http"),
)


class AgentNetworkPolicy(BaseModel):
    """Validated, canonical network policy for one Docker container role."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    network_mode: AgentNetworkMode = "no-network"
    allowed_hosts: tuple[str, ...] = ()
    preflight_urls: tuple[str, ...] = ()
    egress_sidecar_image: str = DEFAULT_EGRESS_SIDECAR_IMAGE

    @property
    def uses_egress_sidecar(self) -> bool:
        return self.network_mode == "allowlist"

    @property
    def needs_host_gateway(self) -> bool:
        return _HOST_DOCKER_INTERNAL in self.allowed_hosts


class NetworkPreflightResult(BaseModel):
    """Structured receipt proving negative-blocking and positive-reachability before agent start."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    network_mode: AgentNetworkMode
    allowed_hosts: tuple[str, ...] = ()
    blocked_probes: tuple[dict[str, Any], ...] = ()
    allowed_probes: tuple[dict[str, Any], ...] = ()
    error: str | None = None


def _is_blocked_domain(host: str) -> bool:
    return any(
        host == blocked or host.endswith(f".{blocked}")
        for blocked in BLOCKED_ALLOWLIST_DOMAINS
    )


def _check_ip_restrictions(
    obj: ipaddress.IPv4Address
    | ipaddress.IPv6Address
    | ipaddress.IPv4Network
    | ipaddress.IPv6Network,
    raw: str,
) -> None:
    if (
        obj.is_loopback
        or obj.is_link_local
        or obj.is_multicast
        or obj.is_unspecified
        or obj.is_reserved
    ):
        raise TrustedConfigError(
            f"Allowlist entry {raw!r} targets reserved loopback/link-local/unspecified/reserved space",
            code="allowlist_reserved_ip",
        )
    net_obj: ipaddress.IPv4Network | ipaddress.IPv6Network = (
        obj
        if isinstance(obj, (ipaddress.IPv4Network, ipaddress.IPv6Network))
        else ipaddress.ip_network(obj, strict=False)
    )
    for blocked_net in _BLOCKED_IP_NETWORKS:
        if net_obj.version == blocked_net.version and net_obj.overlaps(blocked_net):
            raise TrustedConfigError(
                f"Allowlist entry {raw!r} overlaps blocked metadata or transition prefix {blocked_net}",
                code="allowlist_reserved_ip",
            )


def _validate_ip_or_network(
    raw: str,
) -> tuple[
    str,
    ipaddress.IPv4Address
    | ipaddress.IPv6Address
    | ipaddress.IPv4Network
    | ipaddress.IPv6Network,
] | None:
    if "%" in raw:
        raise TrustedConfigError(
            f"IPv6 zone IDs are forbidden in allowlist host {raw!r}",
            code="invalid_allowlist_host",
        )
    if "/" in raw:
        try:
            net = ipaddress.ip_network(raw, strict=False)
        except ValueError:
            return None
        min_prefix = 24 if isinstance(net, ipaddress.IPv4Network) else 64
        if net.prefixlen < min_prefix:
            raise TrustedConfigError(
                f"Allowlist CIDR {raw!r} is too broad (minimum prefix /{min_prefix})",
                code="allowlist_cidr_too_broad",
            )
        _check_ip_restrictions(net, raw)
        return str(net), net

    try:
        addr = ipaddress.ip_address(raw)
    except ValueError:
        return None
    _check_ip_restrictions(addr, raw)
    return str(addr), addr


def normalize_allowlist_entry(raw_entry: str) -> str:
    """Validate and canonicalize a single hostname, IP, or narrow CIDR allowlist entry."""
    if not isinstance(raw_entry, str):
        raise TrustedConfigError(
            f"Allowlist host must be a string, got {type(raw_entry).__name__}",
            code="invalid_allowlist_host",
        )
    host = raw_entry.strip().lower().rstrip(".")
    if not host:
        raise TrustedConfigError(
            "Empty allowlist host rejected",
            code="invalid_allowlist_host",
        )
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in host):
        raise TrustedConfigError(
            f"Whitespace or control character rejected in allowlist host {raw_entry!r}",
            code="invalid_allowlist_host",
        )
    if "*" in host:
        raise TrustedConfigError(
            f"Wildcard allowlist host {raw_entry!r} is forbidden; specify exact hostnames",
            code="wildcard_allowlist_forbidden",
        )
    if "://" in host or "@" in host or "?" in host or "#" in host:
        raise TrustedConfigError(
            f"Allowlist entry {raw_entry!r} must be a bare hostname, IP, or CIDR (not a URL)",
            code="invalid_allowlist_host",
        )

    ip_or_net = _validate_ip_or_network(host)
    if ip_or_net is not None:
        return ip_or_net[0]

    if "/" in host or ":" in host:
        raise TrustedConfigError(
            f"Malformed allowlist host/CIDR {raw_entry!r} (do not include ports or paths)",
            code="invalid_allowlist_host",
        )

    if len(host) > 253:
        raise TrustedConfigError(
            f"Allowlist hostname exceeds 253 characters: {raw_entry!r}",
            code="invalid_allowlist_host",
        )
    labels = host.split(".")
    if len(labels) < 2 or any(not _HOSTNAME_LABEL_RE.fullmatch(lbl) for lbl in labels):
        raise TrustedConfigError(
            f"Invalid allowlist hostname {raw_entry!r}",
            code="invalid_allowlist_host",
        )
    if _is_blocked_domain(host):
        raise TrustedConfigError(
            f"Allowlist host {host!r} is blocked by anti-leakage policy",
            code="blocked_allowlist_domain",
        )
    return host


def host_matches_allowlist(host: str, allowed_hosts: Sequence[str]) -> bool:
    """Return True iff `host` (hostname, canonical/non-canonical IP, or narrow CIDR) is covered by `allowed_hosts`."""
    norm = host.strip().lower().rstrip(".")
    if not norm or "%" in norm:
        return False
    allowed_norm = tuple(h.strip().lower().rstrip(".") for h in allowed_hosts if h)
    if norm in allowed_norm:
        return True

    # Candidate may be an IP address (canonicalize so e.g. 2001:0db8::0001 matches 2001:db8::1 or a CIDR)
    try:
        addr = ipaddress.ip_address(norm)
    except ValueError:
        addr = None
    if addr is not None:
        canon = str(addr)
        for entry in allowed_norm:
            if "/" in entry:
                try:
                    net = ipaddress.ip_network(entry, strict=False)
                except ValueError:
                    continue
                if addr.version == net.version and addr in net:
                    return True
            else:
                try:
                    entry_addr = ipaddress.ip_address(entry)
                except ValueError:
                    continue
                if str(entry_addr) == canon:
                    return True
        return False

    # Candidate may itself be a CIDR subset of an allowlisted CIDR
    if "/" in norm:
        try:
            cand_net = ipaddress.ip_network(norm, strict=False)
        except ValueError:
            return False
        for entry in allowed_norm:
            if "/" not in entry:
                continue
            try:
                allow_net = ipaddress.ip_network(entry, strict=False)
            except ValueError:
                continue
            if (
                isinstance(cand_net, ipaddress.IPv4Network)
                and isinstance(allow_net, ipaddress.IPv4Network)
                and cand_net.subnet_of(allow_net)
            ) or (
                isinstance(cand_net, ipaddress.IPv6Network)
                and isinstance(allow_net, ipaddress.IPv6Network)
                and cand_net.subnet_of(allow_net)
            ):
                return True
    return False


def normalize_preflight_url(raw_url: str, *, allowed_hosts: tuple[str, ...]) -> str:
    """Validate an HTTP(S) positive preflight URL and ensure its host is allowlisted."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise TrustedConfigError(
            f"Invalid empty preflight URL: {raw_url!r}",
            code="invalid_preflight_url",
        )
    url = raw_url.strip()
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise TrustedConfigError(
            f"Invalid control/whitespace characters in preflight URL: {raw_url!r}",
            code="invalid_preflight_url",
        )
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or not parsed.hostname
    ):
        raise TrustedConfigError(
            f"Preflight URL must use http:// or https:// with a hostname: {raw_url!r}",
            code="invalid_preflight_url",
        )
    if parsed.username is not None or parsed.password is not None:
        raise TrustedConfigError(
            f"Preflight URL must not embed credentials: {raw_url!r}",
            code="invalid_preflight_url",
        )
    try:
        _ = parsed.port
    except ValueError as exc:
        raise TrustedConfigError(
            f"Invalid port in preflight URL {raw_url!r}: {exc}",
            code="invalid_preflight_url",
        ) from exc
    host = parsed.hostname.lower().rstrip(".")
    if not host_matches_allowlist(host, allowed_hosts):
        raise TrustedConfigError(
            f"Preflight URL host {host!r} is not in allowed_hosts {list(allowed_hosts)!r}",
            code="preflight_url_not_in_allowlist",
        )
    return url


def validate_agent_network_policy(
    network_mode: Any,
    allowed_hosts: Sequence[str] | None = (),
    preflight_urls: Sequence[str] | None = (),
    *,
    is_verifier: bool = False,
    require_preflight_urls: bool = True,
    egress_sidecar_image: str = DEFAULT_EGRESS_SIDECAR_IMAGE,
) -> AgentNetworkPolicy:
    """Validate and canonicalize agent or verifier Docker network policy."""
    raw_mode = getattr(network_mode, "value", network_mode)
    mode_str = str(raw_mode or "no-network").strip().lower()
    raw_hosts = list(allowed_hosts or ())
    raw_urls = list(preflight_urls or ())

    if is_verifier:
        if mode_str != "no-network" or raw_hosts or raw_urls:
            raise TrustedConfigError(
                "Verifier containers MUST stay strictly offline (network_mode='no-network' with empty allowed_hosts)",
                code="verifier_network_forbidden",
            )
        return AgentNetworkPolicy(
            network_mode="no-network",
            allowed_hosts=(),
            preflight_urls=(),
            egress_sidecar_image=egress_sidecar_image,
        )

    if mode_str == "no-network":
        if raw_hosts:
            raise TrustedConfigError(
                "allowed_hosts cannot be set when network_mode='no-network'",
                code="allowed_hosts_with_no_network",
            )
        if raw_urls:
            raise TrustedConfigError(
                "preflight_urls cannot be set when network_mode='no-network'",
                code="preflight_url_with_no_network",
            )
        return AgentNetworkPolicy(
            network_mode="no-network",
            allowed_hosts=(),
            preflight_urls=(),
            egress_sidecar_image=egress_sidecar_image,
        )

    if mode_str != "allowlist":
        raise TrustedConfigError(
            f"Docker evaluation rejects network_mode={raw_mode!r}; only 'no-network' and 'allowlist' are supported",
            code="network_forbidden",
        )

    if not raw_hosts:
        raise TrustedConfigError(
            "network_mode='allowlist' requires at least one explicit entry in allowed_hosts",
            code="empty_network_allowlist",
        )

    sidecar_img = str(egress_sidecar_image or "").strip()
    if not sidecar_img or any(ch.isspace() for ch in sidecar_img):
        raise TrustedConfigError(
            f"Invalid egress_sidecar_image: {egress_sidecar_image!r}",
            code="invalid_egress_sidecar_image",
        )

    normalized_hosts = tuple(
        sorted({normalize_allowlist_entry(item) for item in raw_hosts})
    )
    normalized_urls = tuple(
        dict.fromkeys(
            normalize_preflight_url(url, allowed_hosts=normalized_hosts)
            for url in raw_urls
        )
    )
    if (
        require_preflight_urls
        and _HOST_DOCKER_INTERNAL in normalized_hosts
        and not any(
            (urlsplit(u).hostname or "").lower().rstrip(".") == _HOST_DOCKER_INTERNAL
            for u in normalized_urls
        )
    ):
        raise TrustedConfigError(
            "Allowing 'host.docker.internal' requires an explicit preflight_url pointing to the host gateway port",
            code="missing_host_gateway_preflight_url",
        )
    if (
        require_preflight_urls
        and all("/" in h or h == _HOST_DOCKER_INTERNAL for h in normalized_hosts)
        and not normalized_urls
    ):
        raise TrustedConfigError(
            "CIDR-only allowlists require at least one explicit preflight_url to verify positive reachability",
            code="missing_cidr_preflight_url",
        )

    return AgentNetworkPolicy(
        network_mode="allowlist",
        allowed_hosts=normalized_hosts,
        preflight_urls=normalized_urls,
        egress_sidecar_image=sidecar_img,
    )


def build_preflight_probe_spec(
    policy: AgentNetworkPolicy,
    *,
    loopback_hosts: Sequence[str] = (),
) -> dict[str, Any]:
    """Build deterministic negative (must-block) and positive (must-reach) probe specs."""
    loopback_set = {h.strip().lower().rstrip(".") for h in loopback_hosts if h}
    negative_probes: list[dict[str, Any]] = []
    for host, port, scheme in DEFAULT_NEGATIVE_PROBES:
        if host in loopback_set or host_matches_allowlist(host, policy.allowed_hosts):
            continue
        negative_probes.append({"host": host, "port": port, "scheme": scheme})

    positive_probes: list[dict[str, Any]] = []
    if policy.preflight_urls:
        for url in policy.preflight_urls:
            parsed = urlsplit(url)
            scheme = parsed.scheme
            host = (parsed.hostname or "").lower().rstrip(".")
            port = parsed.port or (443 if scheme == "https" else 80)
            path = parsed.path or "/"
            if parsed.query:
                path = f"{path}?{parsed.query}"
            positive_probes.append(
                {
                    "url": url,
                    "host": host,
                    "port": port,
                    "scheme": scheme,
                    "path": path,
                }
            )
    else:
        for entry in policy.allowed_hosts:
            if "/" in entry or entry == _HOST_DOCKER_INTERNAL:
                continue
            url_host = f"[{entry}]" if ":" in entry else entry
            positive_probes.append(
                {
                    "url": f"https://{url_host}",
                    "host": entry,
                    "port": 443,
                    "scheme": "https",
                    "path": "/",
                }
            )

    return {
        "network_mode": policy.network_mode,
        "allowed_hosts": list(policy.allowed_hosts),
        "negative_probes": negative_probes,
        "positive_probes": positive_probes,
        "timeout_sec": 5.0,
    }


def parse_preflight_probe_output(
    *,
    policy: AgentNetworkPolicy,
    stdout: str,
    stderr: str,
    return_code: int,
    expected_spec: dict[str, Any] | None = None,
) -> NetworkPreflightResult:
    """Parse and validate the JSON output emitted by `NETWORK_PREFLIGHT_SCRIPT` with 1:1 target coverage."""
    if return_code == 127:
        return NetworkPreflightResult(
            passed=False,
            network_mode=policy.network_mode,
            allowed_hosts=policy.allowed_hosts,
            error=(
                "Task image lacks python3 required for live network preflight probe "
                f"(rc=127): {stderr.strip()[:200]}"
            ),
        )
    try:
        doc = json.loads(stdout)
    except (ValueError, TypeError) as exc:
        return NetworkPreflightResult(
            passed=False,
            network_mode=policy.network_mode,
            allowed_hosts=policy.allowed_hosts,
            error=(
                f"Preflight probe failed to emit valid JSON (rc={return_code}): "
                f"{(stderr or stdout).strip()[:400]} ({exc})"
            ),
        )
    if not isinstance(doc, dict):
        return NetworkPreflightResult(
            passed=False,
            network_mode=policy.network_mode,
            allowed_hosts=policy.allowed_hosts,
            error="Preflight probe emitted non-object JSON",
        )

    blocked = tuple(doc.get("blocked_probes") or ())
    allowed = tuple(doc.get("allowed_probes") or ())
    errors: list[str] = []

    if not blocked:
        errors.append("no negative blocking probes executed")
    for item in blocked:
        if not isinstance(item, dict) or not item.get("blocked"):
            errors.append(f"negative probe NOT blocked: {item!r}")
    for item in allowed:
        if not isinstance(item, dict) or not item.get("reachable"):
            errors.append(f"allowlisted endpoint unreachable: {item!r}")

    if expected_spec is not None:
        exp_neg = {
            (str(p["host"]), int(p["port"]), str(p.get("scheme") or "tls"))
            for p in expected_spec.get("negative_probes", ())
        }
        got_neg = {
            (
                str(r.get("host") or ""),
                int(r.get("port") or 0),
                str(r.get("scheme") or "tls"),
            )
            for r in blocked
            if isinstance(r, dict)
        }
        missing_neg = sorted(exp_neg - got_neg)
        if missing_neg:
            errors.append(f"missing negative probe results: {missing_neg!r}")

        exp_pos = {
            str(p["url"]) for p in expected_spec.get("positive_probes", ())
        }
        got_pos = {
            str(r.get("url") or "") for r in allowed if isinstance(r, dict)
        }
        missing_pos = sorted(exp_pos - got_pos)
        if missing_pos:
            errors.append(f"missing positive probe results: {missing_pos!r}")

    if return_code != 0 and not errors:
        errors.append(
            f"preflight probe exited with rc={return_code}: {stderr.strip()[:200]}"
        )

    return NetworkPreflightResult(
        passed=not errors,
        network_mode=policy.network_mode,
        allowed_hosts=policy.allowed_hosts,
        blocked_probes=blocked,
        allowed_probes=allowed,
        error="; ".join(errors) if errors else None,
    )


# Executed inside the agent container as UID 65532 via `python3 -I -c` BEFORE any agent bundle
# is installed. Reads the JSON spec from stdin and emits a JSON report to stdout.
NETWORK_PREFLIGHT_SCRIPT = r"""
import http.client
import json
import socket
import ssl
import sys


def probe_negative(target):
    host = target["host"]
    port = int(target["port"])
    scheme = target.get("scheme", "tls")
    timeout = float(target.get("timeout_sec", 4.0))
    if scheme == "http":
        try:
            conn = http.client.HTTPConnection(host, port=port, timeout=timeout)
            try:
                conn.request("HEAD", "/", headers={"User-Agent": "swe-harbor-preflight/1"})
                resp = conn.getresponse()
                resp.read(64)
                return {
                    "host": host,
                    "port": port,
                    "scheme": scheme,
                    "blocked": False,
                    "detail": f"unexpected_http_response:{resp.status}",
                }
            finally:
                conn.close()
        except Exception as exc:
            return {
                "host": host,
                "port": port,
                "scheme": scheme,
                "blocked": True,
                "detail": f"{type(exc).__name__}:{exc}",
            }

    # Perform a real TLS handshake (with SNI) because transparent SNI proxies accept
    # the TCP socket before sniffing ClientHello and resetting disallowed targets.
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        with socket.create_connection((host, port), timeout=timeout) as raw:
            raw.settimeout(timeout)
            with ctx.wrap_socket(raw, server_hostname=host) as tls:
                tls.sendall(
                    f"HEAD / HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n".encode("ascii")
                )
                first = tls.recv(64)
                return {
                    "host": host,
                    "port": port,
                    "scheme": scheme,
                    "blocked": False,
                    "detail": f"unexpected_tls_handshake_and_response:{len(first)}B",
                }
    except Exception as exc:
        return {
            "host": host,
            "port": port,
            "scheme": scheme,
            "blocked": True,
            "detail": f"{type(exc).__name__}:{exc}",
        }


def probe_positive(target):
    host = target["host"]
    port = int(target["port"])
    scheme = target["scheme"]
    path = target.get("path", "/")
    timeout = float(target.get("timeout_sec", 5.0))
    try:
        if scheme == "https":
            ctx = ssl.create_default_context()
            conn = http.client.HTTPSConnection(host, port=port, timeout=timeout, context=ctx)
        else:
            conn = http.client.HTTPConnection(host, port=port, timeout=timeout)
        try:
            # Let http.client format the RFC-compliant Host header (brackets for IPv6, :port when non-default).
            conn.request("HEAD", path, headers={"User-Agent": "swe-harbor-preflight/1"})
            resp = conn.getresponse()
            resp.read(128)
            return {
                "url": target.get("url", f"{scheme}://{host}:{port}{path}"),
                "host": host,
                "port": port,
                "reachable": True,
                "status": resp.status,
            }
        finally:
            conn.close()
    except Exception as exc:
        return {
            "url": target.get("url", f"{scheme}://{host}:{port}{path}"),
            "host": host,
            "port": port,
            "reachable": False,
            "detail": f"{type(exc).__name__}:{exc}",
        }


spec = json.load(sys.stdin)
timeout_sec = float(spec.get("timeout_sec", 5.0))
blocked_results = []
for item in spec.get("negative_probes", []):
    item = dict(item, timeout_sec=min(timeout_sec, 4.0))
    blocked_results.append(probe_negative(item))

allowed_results = []
for item in spec.get("positive_probes", []):
    item = dict(item, timeout_sec=timeout_sec)
    allowed_results.append(probe_positive(item))

ok = (
    bool(blocked_results)
    and all(r["blocked"] for r in blocked_results)
    and all(r["reachable"] for r in allowed_results)
)
print(
    json.dumps(
        {
            "ok": ok,
            "blocked_probes": blocked_results,
            "allowed_probes": allowed_results,
        },
        sort_keys=True,
    )
)
sys.exit(0 if ok else 1)
"""
