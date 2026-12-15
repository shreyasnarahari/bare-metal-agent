from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .types import KeystoneError


class EgressError(KeystoneError):
    pass


@dataclass(frozen=True)
class Probe:
    service: str
    kind: str
    target: str
    port: int = 443
    audit_link: str = "declared-offline-policy"

    def __post_init__(self) -> None:
        if self.kind not in ("dns", "tcp", "http") or not self.service or not self.target:
            raise EgressError("invalid egress probe declaration")
        if self.kind == "dns":
            object.__setattr__(self, "port", 53)
        if not 1 <= self.port <= 65535:
            raise EgressError("invalid egress probe port")


def evaluate_probe(probe: Probe, outcome: str, *, detail: str | None = None) -> dict[str, Any]:
    base = {
        "service": probe.service,
        "kind": probe.kind,
        "target": probe.target,
        "port": probe.port,
        "audit_link": probe.audit_link,
        "detail": detail,
    }
    if outcome == "connected":
        return {**base, "status": "unexpected_success", "external_connection": True}
    if outcome in ("refused", "timeout", "dns_error", "network_unreachable"):
        return {**base, "status": "expected_failure", "external_connection": False}
    return {**base, "status": "insufficient_evidence", "external_connection": None}


def socket_probe(probe: Probe, *, timeout: float = 2.0) -> dict[str, Any]:
    if not 0.05 <= timeout <= 10:
        raise ValueError("probe timeout must be in [0.05, 10]")
    try:
        if probe.kind == "dns":
            socket.getaddrinfo(probe.target, 53, type=socket.SOCK_STREAM)
            return evaluate_probe(probe, "connected")
        if probe.kind == "tcp":
            with socket.create_connection((probe.target, probe.port), timeout=timeout):
                pass
            return evaluate_probe(probe, "connected")
        connection_class = http.client.HTTPSConnection if probe.port == 443 else http.client.HTTPConnection
        connection = connection_class(probe.target, probe.port, timeout=timeout)
        try:
            connection.request("GET", "/", headers={"Host": probe.target, "Connection": "close", "User-Agent": "keystone-egress-probe"})
            response = connection.getresponse()
            response.read(1)
        finally:
            connection.close()
        return evaluate_probe(probe, "connected")
    except socket.gaierror:
        return evaluate_probe(probe, "dns_error")
    except (ConnectionRefusedError, TimeoutError):
        return evaluate_probe(probe, "refused")
    except (ssl.SSLError, http.client.RemoteDisconnected, http.client.HTTPException):
        return evaluate_probe(probe, "connected", detail="transport_reached")
    except OSError as exc:
        if exc.errno in (101, 113):
            return evaluate_probe(probe, "network_unreachable")
        return evaluate_probe(probe, "error", detail=type(exc).__name__)


def run_probes(
    probes: Sequence[Probe],
    *,
    executor: Callable[[Probe], Mapping[str, Any]] = socket_probe,
) -> dict[str, Any]:
    if not probes or len(probes) > 256:
        raise EgressError("probe set must contain 1..256 declarations")
    results = [dict(executor(probe)) for probe in probes]
    unexpected = [index for index, result in enumerate(results) if result.get("status") == "unexpected_success"]
    insufficient = [index for index, result in enumerate(results) if result.get("status") == "insufficient_evidence"]
    status = "failed" if unexpected else "insufficient_evidence" if insufficient else "passed"
    return {
        "status": status,
        "probes": results,
        "unexpected_successes": unexpected,
        "insufficient_evidence": insufficient,
        "air_gap_certified": False,
    }


@dataclass(frozen=True)
class Packet:
    source: str
    destination: str
    protocol: str
    source_port: int | None
    destination_port: int | None
    byte_count: int

    @property
    def five_tuple(self) -> str:
        return f"{self.protocol}:{self.source}:{self.source_port}->{self.destination}:{self.destination_port}"


class PcapError(EgressError):
    pass


def _transport(data: bytes, protocol: int, source: str, destination: str, byte_count: int) -> Packet:
    if protocol == 6:
        if len(data) < 20:
            raise PcapError("truncated TCP header", code="truncated_pcap")
        source_port, destination_port = struct.unpack("!HH", data[:4])
        return Packet(source, destination, "tcp", source_port, destination_port, byte_count)
    if protocol == 17:
        if len(data) < 8:
            raise PcapError("truncated UDP header", code="truncated_pcap")
        source_port, destination_port, length = struct.unpack("!HHH", data[:6])
        if length < 8 or length > len(data):
            raise PcapError("truncated UDP datagram", code="truncated_pcap")
        return Packet(source, destination, "udp", source_port, destination_port, byte_count)
    if protocol in (1, 58):
        return Packet(source, destination, "icmp", None, None, byte_count)
    raise PcapError("unsupported transport protocol", code="unparsable_packet")


def _ipv4(data: bytes, byte_count: int) -> Packet:
    if len(data) < 20 or data[0] >> 4 != 4:
        raise PcapError("invalid IPv4 packet", code="unparsable_packet")
    header = (data[0] & 15) * 4
    total = struct.unpack("!H", data[2:4])[0]
    if header < 20 or total < header or total > len(data):
        raise PcapError("truncated IPv4 packet", code="truncated_pcap")
    fragment = struct.unpack("!H", data[6:8])[0]
    if fragment & 0x1FFF:
        raise PcapError("fragmented transport is insufficient evidence", code="unparsable_packet")
    source = str(ipaddress.IPv4Address(data[12:16]))
    destination = str(ipaddress.IPv4Address(data[16:20]))
    return _transport(data[header:total], data[9], source, destination, byte_count)


def _ipv6(data: bytes, byte_count: int) -> Packet:
    if len(data) < 40 or data[0] >> 4 != 6:
        raise PcapError("invalid IPv6 packet", code="unparsable_packet")
    payload_length = struct.unpack("!H", data[4:6])[0]
    if payload_length + 40 > len(data):
        raise PcapError("truncated IPv6 packet", code="truncated_pcap")
    source = str(ipaddress.IPv6Address(data[8:24]))
    destination = str(ipaddress.IPv6Address(data[24:40]))
    protocol = data[6]
    offset = 40
    end = 40 + payload_length
    while protocol in (0, 43, 44, 60):
        if protocol == 44:
            if offset + 8 > end:
                raise PcapError("truncated IPv6 fragment header", code="truncated_pcap")
            fragment = struct.unpack("!H", data[offset + 2 : offset + 4])[0]
            if fragment & 0xFFF8:
                raise PcapError("fragmented transport is insufficient evidence", code="unparsable_packet")
            protocol = data[offset]
            offset += 8
        else:
            if offset + 2 > end:
                raise PcapError("truncated IPv6 extension", code="truncated_pcap")
            following = data[offset]
            length = (data[offset + 1] + 1) * 8
            if offset + length > end:
                raise PcapError("truncated IPv6 extension", code="truncated_pcap")
            protocol = following
            offset += length
    return _transport(data[offset:end], protocol, source, destination, byte_count)


def parse_pcap(path: str | Path, *, max_capture_bytes: int = 64 * 1024 * 1024) -> list[Packet]:
    source = Path(path)
    try:
        size = source.stat().st_size
        if size > max_capture_bytes or size < 24:
            raise PcapError("capture exceeds its bound or has no complete global header", code="insufficient_evidence")
        data = source.read_bytes()
    except OSError as exc:
        raise PcapError("capture is missing", code="insufficient_evidence") from exc
    magic = data[:4]
    formats = {
        b"\xd4\xc3\xb2\xa1": "<",
        b"\xa1\xb2\xc3\xd4": ">",
        b"\x4d\x3c\xb2\xa1": "<",
        b"\xa1\xb2\x3c\x4d": ">",
    }
    if magic not in formats:
        raise PcapError("unknown pcap format", code="insufficient_evidence")
    endian = formats[magic]
    _, major, minor, _, _, snaplen, linktype = struct.unpack(endian + "IHHIIII", data[:24])
    if (major, minor) != (2, 4) or snaplen < 64 or linktype not in (1, 101, 113):
        raise PcapError("unsupported pcap version, snap length, or link type", code="insufficient_evidence")
    packets: list[Packet] = []
    offset = 24
    while offset < len(data):
        if offset + 16 > len(data):
            raise PcapError("truncated packet header", code="truncated_pcap")
        _, _, captured, original = struct.unpack(endian + "IIII", data[offset : offset + 16])
        offset += 16
        if captured > snaplen or captured > max_capture_bytes or original < captured:
            raise PcapError("invalid packet lengths", code="truncated_pcap")
        if original != captured:
            raise PcapError("truncated packet bytes cannot prove zero egress", code="truncated_pcap")
        if offset + captured > len(data):
            raise PcapError("truncated packet payload", code="truncated_pcap")
        frame = data[offset : offset + captured]
        offset += captured
        if linktype == 1:
            if len(frame) < 14:
                raise PcapError("truncated Ethernet frame", code="truncated_pcap")
            ethertype = struct.unpack("!H", frame[12:14])[0]
            payload = frame[14:]
            while ethertype in (0x8100, 0x88A8):
                if len(payload) < 4:
                    raise PcapError("truncated VLAN header", code="truncated_pcap")
                ethertype = struct.unpack("!H", payload[2:4])[0]
                payload = payload[4:]
        elif linktype == 113:
            if len(frame) < 16:
                raise PcapError("truncated Linux cooked frame", code="truncated_pcap")
            ethertype = struct.unpack("!H", frame[14:16])[0]
            payload = frame[16:]
        else:
            if not frame:
                raise PcapError("empty raw IP packet", code="truncated_pcap")
            ethertype = 0x0800 if frame[0] >> 4 == 4 else 0x86DD if frame[0] >> 4 == 6 else 0
            payload = frame
        if ethertype == 0x0800:
            packet = _ipv4(payload, original)
        elif ethertype == 0x86DD:
            packet = _ipv6(payload, original)
        else:
            raise PcapError("non-IP or unsupported Ethernet packet", code="unparsable_packet")
        packets.append(packet)
    return packets


@dataclass(frozen=True)
class AllowedFlow:
    network: str
    protocol: str
    port: int
    direction: str = "outbound"
    category: str = "customer"

    def __post_init__(self) -> None:
        ipaddress.ip_network(self.network, strict=False)
        if self.protocol not in ("tcp", "udp", "icmp") or not 0 <= self.port <= 65535 or self.direction not in ("inbound", "outbound"):
            raise ValueError("invalid allowlist flow")


def _allowed(packet: Packet, direction: str, remote: str, flows: Iterable[AllowedFlow]) -> str | None:
    for flow in flows:
        if (
            ipaddress.ip_address(remote) in ipaddress.ip_network(flow.network, strict=False)
            and flow.protocol == packet.protocol
            and flow.direction == direction
            and flow.port == (packet.destination_port if direction == "outbound" else packet.source_port)
        ):
            return flow.category
    return None


def capture_summary(
    path: str | Path,
    *,
    allowlist: Sequence[AllowedFlow],
    local_addresses: Sequence[str],
    declared_run_start: float,
    declared_run_end: float,
    capture_started: float | None,
    capture_ended: float | None,
    interface: str,
    expected_interface: str,
    capture_complete: bool = True,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "interface": interface,
        "air_gap_certified": False,
        "payload_retained": False,
    }
    if (
        not capture_complete
        or capture_started is None
        or capture_ended is None
        or capture_started > declared_run_start
        or capture_ended < declared_run_end
        or interface != expected_interface
    ):
        return {**base, "status": "insufficient_evidence", "reason": "capture_does_not_cover_complete_declared_run"}
    try:
        packets = parse_pcap(path)
    except PcapError as exc:
        return {**base, "status": "insufficient_evidence", "reason": exc.code}
    if not packets:
        return {**base, "status": "insufficient_evidence", "reason": "empty_capture", "packets": 0}
    local = {ipaddress.ip_address(value) for value in local_addresses}
    non_allowlisted: list[dict[str, Any]] = []
    categories = {"loopback": 0, "customer": 0, "lab": 0}
    for packet in packets:
        source, destination = ipaddress.ip_address(packet.source), ipaddress.ip_address(packet.destination)
        if source.is_loopback and destination.is_loopback:
            categories["loopback"] += 1
            continue
        if source in local:
            direction, remote = "outbound", str(destination)
        elif destination in local:
            direction, remote = "inbound", str(source)
        else:
            non_allowlisted.append({"five_tuple": packet.five_tuple, "bytes": packet.byte_count, "reason": "unknown_local_direction"})
            continue
        category = _allowed(packet, direction, remote, allowlist)
        if category is None:
            non_allowlisted.append({"five_tuple": packet.five_tuple, "bytes": packet.byte_count, "direction": direction})
        else:
            categories[category] = categories.get(category, 0) + 1
    return {
        **base,
        "status": "policy_violation" if non_allowlisted else "verified_zero_non_allowlisted",
        "packets": len(packets),
        "bytes": sum(packet.byte_count for packet in packets),
        "non_allowlisted_packets": len(non_allowlisted),
        "non_allowlisted": non_allowlisted[:100],
        "categories": categories,
        "coverage": {"started": capture_started, "ended": capture_ended},
    }


__all__ = [
    "AllowedFlow",
    "EgressError",
    "Packet",
    "PcapError",
    "Probe",
    "capture_summary",
    "evaluate_probe",
    "parse_pcap",
    "run_probes",
    "socket_probe",
]
