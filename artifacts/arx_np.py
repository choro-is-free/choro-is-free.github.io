"""
arx_np.py - vectorised (numpy) quarter-round-level models of Choro-02 and
ChaCha20, used by avalanche.py and dl_harness.py.

A state batch is a uint32 array of shape (16, N): one column per sample.
Each cipher is described by
    QRS   : its quarter-rounds as (a, b, c, d) tuples, in execution order
            (Choro-02: one double round of 8; ChaCha20: one double round of 8)
    ROT   : its four rotation amounts
    FREE  : the attacker-controlled (counter/nonce) state words
    TOTAL : quarter-rounds in the full permutation
Quarter-round q (1-based) of the full permutation is QRS[(q-1) % 8].

Run this file directly to self-test: the vectorised permutations are checked
against choro.py (Choro-02) and against the `cryptography` package
(ChaCha20 keystream, RFC 8439 layout).
"""
import numpy as np

M = np.uint32(0xFFFFFFFF)


def _rotl(v, n):
    return (v << np.uint32(n)) | (v >> np.uint32(32 - n))


class Cipher:
    def __init__(self, name, qrs, rot, free, total, consts):
        self.name, self.QRS, self.ROT = name, tuple(qrs), tuple(rot)
        self.FREE, self.TOTAL, self.CONSTS = tuple(free), total, dict(consts)

    def qr(self, x, q):
        """Apply quarter-round number q (1-based) in place to batch x."""
        a, b, c, d = self.QRS[(q - 1) % 8]
        r1, r2, r3, r4 = self.ROT
        x[a] += x[b]; x[d] = _rotl(x[d] ^ x[a], r1)
        x[c] += x[d]; x[b] = _rotl(x[b] ^ x[c], r2)
        x[a] += x[b]; x[d] = _rotl(x[d] ^ x[a], r3)
        x[c] += x[d]; x[b] = _rotl(x[b] ^ x[c], r4)

    def perm(self, x, nqr=None):
        y = x.copy()
        for q in range(1, (nqr or self.TOTAL) + 1):
            self.qr(y, q)
        return y

    def random_states(self, n, rng):
        """Random keys and IVs, constants in place."""
        x = rng.integers(0, 2**32, size=(16, n), dtype=np.uint32)
        for slot, c in self.CONSTS.items():
            x[slot] = np.uint32(c)
        return x


CHORO = Cipher(
    "Choro-02",
    qrs=[(0, 1, 2, 3), (0, 4, 8, 12), (5, 6, 7, 4), (5, 9, 13, 1),
         (10, 11, 8, 9), (10, 14, 2, 6), (15, 12, 13, 14), (15, 3, 7, 11)],
    rot=(28, 15, 7, 8),
    free=(0, 1, 4, 8),
    total=64,
    consts={5: 0x55555555, 6: 0xA5555555, 9: 0xA9555555, 10: 0x2AAD5555},
)

CHACHA = Cipher(
    "ChaCha20",
    qrs=[(0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
         (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)],
    rot=(16, 12, 8, 7),
    free=(12, 13, 14, 15),
    total=80,
    consts={0: 0x61707865, 1: 0x3320646E, 2: 0x79622D32, 3: 0x6B206574},
)

CIPHERS = {"choro": CHORO, "chacha": CHACHA}


# ---------------------------------------------------------------- self-test
def _selftest():
    import struct
    rng = np.random.default_rng(0)

    # Choro-02: vectorised permutation + feed-forward == choro.block
    import choro
    x = CHORO.random_states(32, rng)
    ks = CHORO.perm(x) + x
    for j in range(x.shape[1]):
        s = [int(v) for v in x[:, j]]
        ref = struct.unpack("<16I", choro.block(s))
        assert tuple(int(v) for v in ks[:, j]) == ref, "Choro-02 mismatch"
    print("Choro-02 : vectorised permutation matches choro.py on 32 states")

    # ChaCha20: block function == cryptography's ChaCha20 keystream
    from cryptography.hazmat.primitives.ciphers import Cipher as C, algorithms
    for _ in range(32):
        key = rng.bytes(32); nonce = rng.bytes(12)
        ctr = int(rng.integers(0, 2**32))
        st = np.zeros((16, 1), dtype=np.uint32)
        for i, c in CHACHA.CONSTS.items(): st[i] = c
        st[4:12, 0] = struct.unpack("<8I", key)
        st[12, 0] = ctr
        st[13:16, 0] = struct.unpack("<3I", nonce)
        ks = CHACHA.perm(st) + st
        mine = struct.pack("<16I", *(int(v) for v in ks[:, 0]))
        enc = C(algorithms.ChaCha20(key, struct.pack("<I", ctr) + nonce),
                mode=None).encryptor()
        assert enc.update(bytes(64)) == mine, "ChaCha20 mismatch"
    print("ChaCha20 : vectorised permutation matches `cryptography` on 32 blocks")


if __name__ == "__main__":
    _selftest()
