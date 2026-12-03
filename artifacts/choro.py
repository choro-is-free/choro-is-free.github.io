"""
choro.py - pure-Python, interoperable implementation of the "Choro-02" stream
cipher found in libharpia.so.

Reverse-engineered from the aarch64 build of libharpia.so and validated
byte-for-byte against the binary via emulation of its core routine.

Choro-02 is ChaCha-shaped (16 x uint32 ARX state, quarter-rounds, 64-byte
blocks, final feed-forward add) but is NOT ChaCha20.  It differs in four
independent ways:

  * constants      : 55555555 a5555555 a9555555 2aad5555   (not "expand 32-byte k")
  * state layout   : key/nonce/counter words sit in unusual slots (see _setup)
  * rotations      : ROTL 28, 15, 7, 8                     (ChaCha: 16, 12, 8, 7)
  * round pattern  : the two alternating quarter-round partitions below are
                     *interleaved*, not run as two clean rounds
  * 8 double rounds (16 rounds) rather than 10

Two variants, mirroring the libsodium-style API in the binary:

  choro02        - 8-byte nonce,  64-bit block counter (words 0 and 4)
  choro02_ietf   - 12-byte nonce, 32-bit block counter (word 0)

Public API mirrors the exported symbols:

  harpia_stream_choro_02(clen, nonce, key)            -> keystream
  harpia_stream_choro_02_xor(m, nonce, key)           -> xor with keystream
  harpia_stream_choro_02_xor_ic(m, nonce, ic, key)    -> ... from block `ic`
  ... and the _ietf equivalents.
"""

from __future__ import annotations

import struct

__all__ = [
    "KEYBYTES", "NONCEBYTES", "IETF_NONCEBYTES", "BLOCKBYTES",
    "stream", "stream_xor", "stream_xor_ic",
    "ietf_stream", "ietf_stream_xor", "ietf_stream_xor_ic",
    "block",
]

M32 = 0xFFFFFFFF

KEYBYTES = 32           # harpia_stream_choro_02_keybytes
NONCEBYTES = 8          # harpia_stream_choro_02_noncebytes
IETF_NONCEBYTES = 12    # harpia_stream_choro_02_ietf_noncebytes
BLOCKBYTES = 64

# Constants live in state words 5, 6, 9, 10.
CONST = (0x55555555, 0xA5555555, 0xA9555555, 0x2AAD5555)

ROUNDS = 16  # == 8 iterations of the double round below

# Quarter-round rotation amounts (left rotations), in application order.
_R1, _R2, _R3, _R4 = 28, 15, 7, 8

# The eight quarter-rounds of one "double round", in the exact order the
# reference applies them.  They alternate between two partitions of the state:
#   P1 = (0,1,2,3) (5,6,7,4) (10,11,8,9) (15,12,13,14)
#   P2 = (0,4,8,12) (5,9,13,1) (10,14,2,6) (15,3,7,11)
# but a P2 round for a given word may precede its P1 round, so the order
# below is load-bearing -- do not regroup it.
_ROUND = (
    (0, 1, 2, 3),
    (0, 4, 8, 12),
    (5, 6, 7, 4),
    (5, 9, 13, 1),
    (10, 11, 8, 9),
    (10, 14, 2, 6),
    (15, 12, 13, 14),
    (15, 3, 7, 11),
)


def _rotl(v: int, n: int) -> int:
    return ((v << n) | (v >> (32 - n))) & M32


def _qr(x: list, a: int, b: int, c: int, d: int) -> None:
    x[a] = (x[a] + x[b]) & M32
    x[d] = _rotl(x[d] ^ x[a], _R1)
    x[c] = (x[c] + x[d]) & M32
    x[b] = _rotl(x[b] ^ x[c], _R2)
    x[a] = (x[a] + x[b]) & M32
    x[d] = _rotl(x[d] ^ x[a], _R3)
    x[c] = (x[c] + x[d]) & M32
    x[b] = _rotl(x[b] ^ x[c], _R4)


def block(state) -> bytes:
    """Permute a 16-word state and serialise the 64-byte keystream block."""
    x = list(state)
    for _ in range(ROUNDS // 2):
        for a, b, c, d in _ROUND:
            _qr(x, a, b, c, d)
    return struct.pack("<16I", *[(x[i] + state[i]) & M32 for i in range(16)])


def _setup(key: bytes, nonce: bytes, counter: int, ietf: bool) -> list:
    """Build the initial 16-word state.

    Slot map (our index <- what goes there):

        0  counter lo          8  nonce[1]  / ietf nonce[2]
        1  nonce[0] / n[1]     9  CONST[2]
        2  key[7]             10  CONST[3]
        3  key[0]             11  key[2]
        4  counter hi / n[0]  12  key[4]
        5  CONST[0]           13  key[5]
        6  CONST[1]           14  key[6]
        7  key[1]             15  key[3]
    """
    if len(key) != KEYBYTES:
        raise ValueError("key must be %d bytes" % KEYBYTES)
    want = IETF_NONCEBYTES if ietf else NONCEBYTES
    if len(nonce) != want:
        raise ValueError("nonce must be %d bytes" % want)

    k = struct.unpack("<8I", key)
    s = [0] * 16
    s[5], s[6], s[9], s[10] = CONST
    s[2], s[3], s[7], s[11] = k[7], k[0], k[1], k[2]
    s[12], s[13], s[14], s[15] = k[4], k[5], k[6], k[3]

    if ietf:
        n = struct.unpack("<3I", nonce)
        if not 0 <= counter <= M32:
            raise ValueError("ietf counter must fit in 32 bits")
        s[0] = counter & M32
        s[4], s[1], s[8] = n[0], n[1], n[2]
    else:
        n = struct.unpack("<2I", nonce)
        if not 0 <= counter < (1 << 64):
            raise ValueError("counter must fit in 64 bits")
        s[0] = counter & M32
        s[4] = (counter >> 32) & M32
        s[1], s[8] = n[0], n[1]
    return s


def _keystream_xor(data: bytes, key: bytes, nonce: bytes, counter: int,
                   ietf: bool) -> bytes:
    s = _setup(key, nonce, counter, ietf)
    out = bytearray(len(data))
    for off in range(0, len(data), BLOCKBYTES):
        ks = block(s)
        chunk = data[off:off + BLOCKBYTES]
        out[off:off + len(chunk)] = bytes(a ^ b for a, b in zip(chunk, ks))
        # Counter increment, exactly as the reference does it: word 0 with
        # carry into word 4.  Note this is shared by both variants, so an
        # IETF counter overflow bleeds into nonce word 0 (after 256 GiB).
        s[0] = (s[0] + 1) & M32
        if s[0] == 0:
            s[4] = (s[4] + 1) & M32
    return bytes(out)


# ---------------------------------------------------------------- public API

def stream(clen: int, nonce: bytes, key: bytes) -> bytes:
    """harpia_stream_choro_02 - raw keystream, counter starts at 0."""
    return _keystream_xor(b"\x00" * clen, key, nonce, 0, False)


def stream_xor(m: bytes, nonce: bytes, key: bytes) -> bytes:
    """harpia_stream_choro_02_xor"""
    return _keystream_xor(m, key, nonce, 0, False)


def stream_xor_ic(m: bytes, nonce: bytes, ic: int, key: bytes) -> bytes:
    """harpia_stream_choro_02_xor_ic - start at 64-byte block `ic`."""
    return _keystream_xor(m, key, nonce, ic, False)


def ietf_stream(clen: int, nonce: bytes, key: bytes) -> bytes:
    """harpia_stream_choro_02_ietf"""
    return _keystream_xor(b"\x00" * clen, key, nonce, 0, True)


def ietf_stream_xor(m: bytes, nonce: bytes, key: bytes) -> bytes:
    """harpia_stream_choro_02_ietf_xor"""
    return _keystream_xor(m, key, nonce, 0, True)


def ietf_stream_xor_ic(m: bytes, nonce: bytes, ic: int, key: bytes) -> bytes:
    """harpia_stream_choro_02_ietf_xor_ic"""
    return _keystream_xor(m, key, nonce, ic, True)
