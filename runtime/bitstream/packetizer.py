import struct
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

PROTOCOL_VERSION = 1
HEADER_STRUCT = struct.Struct("!BHIB")
HEADER_SIZE = HEADER_STRUCT.size  # 8 bytes: version(1), seq_num(2), timestamp(4), stages(1)
MAX_MTU_BYTES = 1200


class PacketError(ValueError):
    """Raised when packing or unpacking a Stream-VQ bitstream packet fails validation."""


@dataclass(frozen=True)
class AudioPacket:
    version: int
    seq_num: int
    timestamp: int
    stages_present: int
    codes: tuple[int, ...]


def payload_size_bytes(stages_present: int, bits_per_code: int = 10) -> int:
    """Return packed payload length in bytes: ceil(stages_present * bits_per_code / 8)."""
    if stages_present < 1 or stages_present > 255:
        raise PacketError(f"stages_present must be in [1, 255], got {stages_present}")
    if bits_per_code < 1 or bits_per_code > 32:
        raise PacketError(f"bits_per_code must be in [1, 32], got {bits_per_code}")
    return (stages_present * bits_per_code + 7) // 8


def pack_packet(
    codes: Sequence[int] | np.ndarray,
    *,
    seq_num: int,
    timestamp: int,
    bits_per_code: int = 10,
    max_stages: int = 8,
    version: int = PROTOCOL_VERSION,
) -> bytes:
    """Pack RVQ stage codes and network-order header into a single UDP-ready byte payload."""
    if version != PROTOCOL_VERSION:
        raise PacketError(f"Unsupported protocol version: {version}")
    if not 0 <= seq_num <= 0xFFFF:
        raise PacketError(f"seq_num must fit uint16 [0, 65535], got {seq_num}")
    if not 0 <= timestamp <= 0xFFFFFFFF:
        raise PacketError(f"timestamp must fit uint32 [0, 4294967295], got {timestamp}")

    code_list = [int(c) for c in (codes.tolist() if isinstance(codes, np.ndarray) else codes)]
    stages_present = len(code_list)
    if stages_present < 1 or stages_present > max_stages:
        raise PacketError(f"stages_present must be in [1, {max_stages}], got {stages_present}")

    payload_len = payload_size_bytes(stages_present, bits_per_code)
    if HEADER_SIZE + payload_len >= MAX_MTU_BYTES:
        raise PacketError(f"Packet size {HEADER_SIZE + payload_len} exceeds MTU < {MAX_MTU_BYTES}")

    max_code = (1 << bits_per_code) - 1
    acc = 0
    for idx, code in enumerate(code_list):
        if code < 0 or code > max_code:
            raise PacketError(
                f"Code at stage {idx} out of range [0, {max_code}] for "
                f"{bits_per_code}-bit codes: {code}"
            )
        acc = (acc << bits_per_code) | code

    pad_bits = payload_len * 8 - stages_present * bits_per_code
    payload = (acc << pad_bits).to_bytes(payload_len, byteorder="big")
    header = HEADER_STRUCT.pack(version, seq_num, timestamp, stages_present)
    return header + payload


def unpack_packet(
    data: bytes | bytearray | memoryview,
    *,
    bits_per_code: int = 10,
    max_stages: int = 8,
) -> AudioPacket:
    """Validate and unpack a network-order Stream-VQ packet into an AudioPacket."""
    raw = bytes(data)
    if len(raw) < HEADER_SIZE:
        raise PacketError(f"Truncated header: expected >= {HEADER_SIZE} bytes, got {len(raw)}")
    if len(raw) >= MAX_MTU_BYTES:
        raise PacketError(f"Oversized packet: {len(raw)} bytes >= MTU {MAX_MTU_BYTES}")

    version, seq_num, timestamp, stages_present = HEADER_STRUCT.unpack_from(raw, 0)
    if version != PROTOCOL_VERSION:
        raise PacketError(f"Invalid protocol version: expected {PROTOCOL_VERSION}, got {version}")
    if stages_present < 1 or stages_present > max_stages:
        raise PacketError(
            f"Invalid stages_present: expected in [1, {max_stages}], got {stages_present}"
        )

    expected_payload = payload_size_bytes(stages_present, bits_per_code)
    expected_total = HEADER_SIZE + expected_payload
    if len(raw) != expected_total:
        raise PacketError(
            f"Invalid packet length for {stages_present} stages: "
            f"expected {expected_total} bytes, got {len(raw)}"
        )

    payload_int = int.from_bytes(raw[HEADER_SIZE:], byteorder="big")
    total_bits = expected_payload * 8
    mask = (1 << bits_per_code) - 1
    codes: list[int] = []
    for i in range(stages_present):
        shift = total_bits - (i + 1) * bits_per_code
        codes.append((payload_int >> shift) & mask)

    return AudioPacket(
        version=version,
        seq_num=seq_num,
        timestamp=timestamp,
        stages_present=stages_present,
        codes=tuple(codes),
    )
