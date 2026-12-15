from __future__ import annotations

import ipaddress
import struct
from pathlib import Path

import pytest

from keystone.egress import AllowedFlow, PcapError, Probe, capture_summary, parse_pcap, run_probes


def tcp4(source: str, destination: str, source_port: int = 12345, destination_port: int = 443) -> bytes:
    source_bytes = ipaddress.IPv4Address(source).packed
    destination_bytes = ipaddress.IPv4Address(destination).packed
    header = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 40, 0, 0, 64, 6, 0, source_bytes, destination_bytes)
    tcp = struct.pack("!HHIIHHHH", source_port, destination_port, 0, 0, 0x5000, 65535, 0, 0)
    return struct.pack("!6s6sH", b"\x00" * 6, b"\x01" * 6, 0x0800) + header + tcp


def udp4(source: str, destination: str, source_port: int, destination_port: int) -> bytes:
    header = struct.pack(
        "!BBHHHBBH4s4s", 0x45, 0, 28, 0, 0, 64, 17, 0,
        ipaddress.IPv4Address(source).packed, ipaddress.IPv4Address(destination).packed,
    )
    udp = struct.pack("!HHHH", source_port, destination_port, 8, 0)
    return struct.pack("!6s6sH", b"\x00" * 6, b"\x01" * 6, 0x0800) + header + udp


def tcp6(source: str, destination: str, source_port: int = 12345, destination_port: int = 443) -> bytes:
    header = struct.pack(
        "!IHBB16s16s", 0x60000000, 20, 6, 64,
        ipaddress.IPv6Address(source).packed, ipaddress.IPv6Address(destination).packed,
    )
    tcp = struct.pack("!HHIIHHHH", source_port, destination_port, 0, 0, 0x5000, 65535, 0, 0)
    return struct.pack("!6s6sH", b"\x00" * 6, b"\x01" * 6, 0x86DD) + header + tcp


def pcap(path: Path, packets: list[bytes]) -> Path:
    data = bytearray(struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
    for packet in packets:
        data.extend(struct.pack("<IIII", 1, 0, len(packet), len(packet)))
        data.extend(packet)
    path.write_bytes(data)
    return path


def metadata(path: Path, **overrides):
    values = {
        "local_addresses": ["192.0.2.10", "2001:db8::10"],
        "declared_run_start": 10.0,
        "declared_run_end": 20.0,
        "capture_started": 9.0,
        "capture_ended": 21.0,
        "interface": "eth0",
        "expected_interface": "eth0",
        "capture_complete": True,
    }
    values.update(overrides)
    return values


def test_probe_success_is_violation_and_missing_outcome_is_insufficient():
    probes = [Probe("core", "tcp", "192.0.2.1", 443), Probe("core", "dns", "example.invalid")]
    outcomes = iter(({"status": "unexpected_success", "external_connection": True}, {"status": "insufficient_evidence", "external_connection": None}))
    result = run_probes(probes, executor=lambda probe: next(outcomes))
    assert result["status"] == "failed" and result["unexpected_successes"] == [0]
    result = run_probes(probes, executor=lambda probe: {"status": "expected_failure", "external_connection": False})
    assert result["status"] == "passed" and not result["air_gap_certified"]


def test_ipv4_ipv6_and_dns_packets_parse_five_tuples(tmp_path):
    path = pcap(tmp_path / "capture.pcap", [tcp4("192.0.2.10", "192.0.2.20"), tcp6("2001:db8::10", "2001:db8::20"), udp4("192.0.2.10", "192.0.2.53", 53000, 53)])
    packets = parse_pcap(path)
    assert [(packet.protocol, packet.destination_port) for packet in packets] == [("tcp", 443), ("tcp", 443), ("udp", 53)]
    assert packets[1].source == "2001:db8::10"


def test_complete_capture_with_only_allowlisted_flow_is_zero_non_allowlisted(tmp_path):
    path = pcap(tmp_path / "capture.pcap", [tcp4("192.0.2.10", "192.0.2.20"), tcp6("2001:db8::10", "2001:db8::20")])
    flows = [AllowedFlow("192.0.2.0/24", "tcp", 443, category="lab"), AllowedFlow("2001:db8::/32", "tcp", 443, category="lab")]
    result = capture_summary(path, allowlist=flows, **metadata(path))
    assert result["status"] == "verified_zero_non_allowlisted" and result["non_allowlisted_packets"] == 0
    assert result["categories"]["lab"] == 2 and not result["air_gap_certified"]


def test_non_allowlisted_flow_and_loopback_are_reported_separately(tmp_path):
    path = pcap(tmp_path / "capture.pcap", [tcp4("192.0.2.10", "198.51.100.1"), tcp4("127.0.0.1", "127.0.0.1")])
    result = capture_summary(path, allowlist=[], **metadata(path))
    assert result["status"] == "policy_violation" and result["non_allowlisted_packets"] == 1
    assert result["categories"]["loopback"] == 1


def test_empty_truncated_missing_and_incomplete_capture_are_never_zero_packet_success(tmp_path):
    empty = pcap(tmp_path / "empty.pcap", [])
    assert capture_summary(empty, allowlist=[], **metadata(empty))["status"] == "insufficient_evidence"
    truncated = tmp_path / "truncated.pcap"
    truncated.write_bytes(empty.read_bytes()[:-1])
    with pytest.raises(PcapError):
        parse_pcap(truncated)
    assert capture_summary(tmp_path / "missing.pcap", allowlist=[], **metadata(empty))["status"] == "insufficient_evidence"
    valid = pcap(tmp_path / "valid.pcap", [tcp4("192.0.2.10", "192.0.2.20")])
    assert capture_summary(valid, allowlist=[], **metadata(valid, capture_started=11))["status"] == "insufficient_evidence"


def test_truncated_packet_bytes_are_insufficient(tmp_path):
    packet = tcp4("192.0.2.10", "192.0.2.20")
    path = tmp_path / "snap.pcap"
    data = bytearray(struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
    data.extend(struct.pack("<IIII", 1, 0, len(packet) - 1, len(packet)))
    data.extend(packet[:-1])
    path.write_bytes(data)
    with pytest.raises(PcapError, match="truncated"):
        parse_pcap(path)
