"""
rx_harness.py - empirical rotational / rotational-XOR (RX) bias test for the
Choro-02 permutation, with ChaCha as a baseline under the identical harness.

Pairs:  X' = rotl(X, g) on every attacker/key word; constant words stay fixed,
so they carry an RX-difference  rotl(c,g) ^ c  -- exactly as in a related-key
setting where key, nonce and counter are rotated but the constants are not.
After r quarter-rounds we look at  D = rotl(P(X), g) ^ P(X')  bit by bit and
report the largest bias |Pr[D_bit = 0] - 1/2| over all 512 bits.

Usage:  python3 rx_harness.py [log2_samples] [gamma ...]
"""
import sys
import numpy as np

M = np.uint32

def rotl(v, n):
    n %= 32
    return v if n == 0 else (v << M(n)) | (v >> M(32 - n))

def qr(x, a, b, c, d, r):
    x[a] += x[b]; x[d] = rotl(x[d] ^ x[a], r[0])
    x[c] += x[d]; x[b] = rotl(x[b] ^ x[c], r[1])
    x[a] += x[b]; x[d] = rotl(x[d] ^ x[a], r[2])
    x[c] += x[d]; x[b] = rotl(x[b] ^ x[c], r[3])

CHORO = dict(
    rot=(28, 15, 7, 8),
    seq=[(0,1,2,3),(0,4,8,12),(5,6,7,4),(5,9,13,1),
         (10,11,8,9),(10,14,2,6),(15,12,13,14),(15,3,7,11)],
    const_slots=(5, 6, 9, 10),
    consts=(0x55555555, 0xA5555555, 0xA9555555, 0x2AAD5555),
)
CHACHA = dict(
    rot=(16, 12, 8, 7),
    seq=[(0,4,8,12),(1,5,9,13),(2,6,10,14),(3,7,11,15),
         (0,5,10,15),(1,6,11,12),(2,7,8,13),(3,4,9,14)],
    const_slots=(0, 1, 2, 3),
    consts=(0x61707865, 0x3320646E, 0x79622D32, 0x6B206574),
)

def run(cipher, nqr_list, g, n, rng, pure=False):
    x = rng.integers(0, 2**32, size=(16, n), dtype=np.uint32)
    if not pure:
        for s, c in zip(cipher["const_slots"], cipher["consts"]):
            x[s] = M(c)
    y = rotl(x.copy(), g)
    if not pure:
        for s, c in zip(cipher["const_slots"], cipher["consts"]):
            y[s] = M(c)                      # constants are NOT rotated
    out, done, seq = {}, 0, cipher["seq"]
    for target in sorted(nqr_list):
        while done < target:
            a, b, c, d = seq[done % 8]
            qr(x, a, b, c, d, cipher["rot"]); qr(y, a, b, c, d, cipher["rot"])
            done += 1
        D = rotl(x, g) ^ y
        ones = np.zeros((16, 32))
        for bit in range(32):
            ones[:, bit] = ((D >> M(bit)) & M(1)).mean(axis=1)
        out[target] = np.abs(ones - 0.5).max()
    return out

def main():
    logn = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    gammas = [int(a) for a in sys.argv[2:]] or [1, 2]
    n = 1 << logn
    noise = 0.5 / np.sqrt(n)
    thresh = 5 * noise                       # ~5 sigma, fine for 512 tests
    nqr = list(range(1, 25))
    rng = np.random.default_rng(1)
    print("samples 2^%d, significance threshold 2^%.1f" % (logn, np.log2(thresh)))
    for pure in (True, False):
        print("\n== %s ==" % ("pure rotational (no constants)" if pure
                              else "RX with real constants"))
        for g in gammas:
            for name, ciph in (("Choro", CHORO), ("ChaCha", CHACHA)):
                res = run(ciph, nqr, g, n, rng, pure)
                last = max([q for q, b in res.items() if b > thresh], default=0)
                row = " ".join("%5.1f" % np.log2(max(res[q], 1e-12)) for q in nqr)
                print("g=%d %-6s last biased QR = %2d | log2 bias per QR: %s"
                      % (g, name, last, row))

if __name__ == "__main__":
    main()
