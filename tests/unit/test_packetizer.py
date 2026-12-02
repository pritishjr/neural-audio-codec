import numpy as np
import pytest

from runtime.bitstream.packetizer import (
    HEADER_SIZE,
    HEADER_STRUCT,
    MAX_MTU_BYTES,
    PROTOCOL_VERSION,
    PacketError,
    pack_packet,
    payload_size_bytes,
    unpack_packet,
)


@pytest.mark.parametrize("stages", range(1, 9))
def test_packetizer_roundtrip_1_to_8_stages(stages: int) -> None:
    rng = np.random.default_rng(stages)
    codes = rng.integers(0, 1024, size=stages, dtype=np.int64)
    raw = pack_packet(codes, seq_num=42 + stages, timestamp=1000 + stages, bits_per_code=10)

    expected_len = HEADER_SIZE + payload_size_bytes(stages, 10)
    assert len(raw) == expected_len
    if stages == 8:
        assert len(raw) == 18

    pkt = unpack_packet(raw, bits_per_code=10)
    assert pkt.version == PROTOCOL_VERSION
    assert pkt.seq_num == 42 + stages
    assert pkt.timestamp == 1000 + stages
    assert pkt.stages_present == stages
    assert pkt.codes == tuple(int(c) for c in codes)


def test_packetizer_seq_num_uint16_wraparound_and_timestamp_bounds() -> None:
    for seq in (0, 1, 65534, 65535):
        raw = pack_packet([0, 1023, 512], seq_num=seq, timestamp=0xFFFFFFFF)
        pkt = unpack_packet(raw)
        assert pkt.seq_num == seq
        assert pkt.timestamp == 0xFFFFFFFF
        assert pkt.codes == (0, 1023, 512)

    with pytest.raises(PacketError, match="seq_num"):
        pack_packet([1], seq_num=65536, timestamp=0)
    with pytest.raises(PacketError, match="seq_num"):
        pack_packet([1], seq_num=-1, timestamp=0)
    with pytest.raises(PacketError, match="timestamp"):
        pack_packet([1], seq_num=0, timestamp=0x100000000)


def test_packetizer_rejects_out_of_range_codes_and_invalid_stages() -> None:
    with pytest.raises(PacketError, match="out of range"):
        pack_packet([1024], seq_num=0, timestamp=0, bits_per_code=10)
    with pytest.raises(PacketError, match="out of range"):
        pack_packet([-1], seq_num=0, timestamp=0, bits_per_code=10)
    with pytest.raises(PacketError, match="stages_present"):
        pack_packet([], seq_num=0, timestamp=0)
    with pytest.raises(PacketError, match="stages_present"):
        pack_packet([0] * 9, seq_num=0, timestamp=0, max_stages=8)


def test_unpack_rejects_truncated_oversized_and_invalid_version() -> None:
    valid = pack_packet([10, 20, 30, 40, 50, 60, 70, 80], seq_num=7, timestamp=99)

    # Truncated header and truncated payload.
    for cut in (0, 1, 7, 8, len(valid) - 1):
        with pytest.raises(PacketError):
            unpack_packet(valid[:cut])

    # Trailing extra byte and >= MTU oversized packet.
    with pytest.raises(PacketError, match="Invalid packet length"):
        unpack_packet(valid + b"\x00")
    with pytest.raises(PacketError, match="Oversized"):
        unpack_packet(b"\x01" * MAX_MTU_BYTES)

    # Invalid protocol version and zero/too-many stages.
    bad_ver = HEADER_STRUCT.pack(2, 0, 0, 1) + b"\x00\x00"
    with pytest.raises(PacketError, match="Invalid protocol version"):
        unpack_packet(bad_ver)

    zero_stages = HEADER_STRUCT.pack(1, 0, 0, 0)
    with pytest.raises(PacketError, match="Invalid stages_present"):
        unpack_packet(zero_stages)

    too_many_stages = HEADER_STRUCT.pack(1, 0, 0, 9) + b"\x00" * 12
    with pytest.raises(PacketError, match="Invalid stages_present"):
        unpack_packet(too_many_stages)
