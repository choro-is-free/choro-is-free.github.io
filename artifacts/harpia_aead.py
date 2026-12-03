"""
harpia_aead.py - interoperable implementation of libharpia's AEAD
(harpia_cifra_autentica / harpia_decifra_verifica).

Recovered from the aarch64 build of libharpia.so (encrypt at 0x1bf84,
decrypt at 0x1c138, reached through the dispatch table at 0x412d8):

    N        = 12 random bytes                        (harpia_aleatorio_buffer)
    C        = Choro-02-IETF(K, N, counter=0) xor P   (harpia_cifra)
    L        = le64(len(P))
    mac_key  = BLAKE2b-256(N, key=K)                  (harpia_hash)
    T        = Poly1305(mac_key, N || C || L)         (harpia_autentica)

    sealed   = N || C || L || T                       (OVERHEAD = 36)

Decryption mirrors the binary's order: verify the tag over everything but
the tag, then require L == len(sealed) - 36, then decrypt.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import struct

import choro

__all__ = ["KEYBYTES", "NONCEBYTES", "TAGBYTES", "OVERHEAD",
           "AuthenticationError", "seal", "open"]

KEYBYTES = 32
NONCEBYTES = 12
TAGBYTES = 16
LENBYTES = 8
OVERHEAD = NONCEBYTES + LENBYTES + TAGBYTES  # 36


class AuthenticationError(ValueError):
    """Raised for any malformed or forged sealed message."""


def _poly1305(key: bytes, msg: bytes) -> bytes:
    r = int.from_bytes(key[:16], "little") & 0x0FFFFFFC0FFFFFFC0FFFFFFC0FFFFFFF
    s = int.from_bytes(key[16:32], "little")
    p = (1 << 130) - 5
    acc = 0
    for i in range(0, len(msg), 16):
        block = msg[i:i + 16] + b"\x01"
        acc = (acc + int.from_bytes(block, "little")) * r % p
    return ((acc + s) & ((1 << 128) - 1)).to_bytes(16, "little")


def _tag(key: bytes, nonce: bytes, authed: bytes) -> bytes:
    mac_key = hashlib.blake2b(nonce, key=key, digest_size=32).digest()
    return _poly1305(mac_key, authed)


def seal(plaintext: bytes, key: bytes, nonce: bytes | None = None) -> bytes:
    """harpia_cifra_autentica. `nonce` is for known-answer tests only; the
    library always draws it at random."""
    if len(key) != KEYBYTES:
        raise ValueError("key must be %d bytes" % KEYBYTES)
    if nonce is None:
        nonce = os.urandom(NONCEBYTES)
    elif len(nonce) != NONCEBYTES:
        raise ValueError("nonce must be %d bytes" % NONCEBYTES)
    ct = choro.ietf_stream_xor_ic(plaintext, nonce, 0, key)
    authed = nonce + ct + struct.pack("<Q", len(plaintext))
    return authed + _tag(key, nonce, authed)


def open(sealed: bytes, key: bytes) -> bytes:  # noqa: A001 - mirrors API
    """harpia_decifra_verifica."""
    if len(key) != KEYBYTES:
        raise ValueError("key must be %d bytes" % KEYBYTES)
    if len(sealed) < OVERHEAD:
        raise AuthenticationError("message too short")
    nonce = sealed[:NONCEBYTES]
    authed, tag = sealed[:-TAGBYTES], sealed[-TAGBYTES:]
    if not hmac.compare_digest(_tag(key, nonce, authed), tag):
        raise AuthenticationError("tag mismatch")
    ptlen = struct.unpack("<Q", sealed[-TAGBYTES - LENBYTES:-TAGBYTES])[0]
    if ptlen != len(sealed) - OVERHEAD:
        raise AuthenticationError("length field mismatch")
    ct = sealed[NONCEBYTES:NONCEBYTES + ptlen]
    return choro.ietf_stream_xor_ic(ct, nonce, 0, key)
