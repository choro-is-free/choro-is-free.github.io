"""
avalanche.py - single-bit avalanche of Choro-02 and ChaCha20 per quarter-round
(Table 4, row "1-bit avalanche (mean >= 250)").

For each sample: a random state (random key and IV, constants in place), one
random bit flipped in one random word among all 16, both states permuted for
q quarter-rounds without feed-forward; we report the mean Hamming distance of
the two 512-bit outputs. An ideal permutation gives 256. The table reports the
first q at which the mean reaches the threshold (default 250).

    python3 avalanche.py                    # 2^16 samples, q = 0..32
    python3 avalanche.py --log2n 20 --threshold 250
"""
import argparse
import numpy as np
from arx_np import CIPHERS


def popcount32(v):
    v = v - ((v >> np.uint32(1)) & np.uint32(0x55555555))
    v = (v & np.uint32(0x33333333)) + ((v >> np.uint32(2)) & np.uint32(0x33333333))
    v = (v + (v >> np.uint32(4))) & np.uint32(0x0F0F0F0F)
    return (v * np.uint32(0x01010101)) >> np.uint32(24)


def avalanche(cipher, n, qmax, rng, chunk=1 << 16):
    tot = np.zeros(qmax + 1)
    done = 0
    while done < n:
        m = min(chunk, n - done)
        x = cipher.random_states(m, rng)
        y = x.copy()
        w = rng.integers(0, 16, size=m)
        b = rng.integers(0, 32, size=m).astype(np.uint32)
        y[w, np.arange(m)] ^= (np.uint32(1) << b)
        for q in range(qmax + 1):
            if q:
                cipher.qr(x, q); cipher.qr(y, q)
            tot[q] += popcount32(x ^ y).sum(dtype=np.int64)
        done += m
    return tot / n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log2n", type=int, default=16)
    ap.add_argument("--qmax", type=int, default=32)
    ap.add_argument("--threshold", type=float, default=250.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    n = 1 << a.log2n
    res = {}
    for key, c in CIPHERS.items():
        res[key] = avalanche(c, n, a.qmax, np.random.default_rng(a.seed))
    print(f"mean Hamming distance after q QRs, {n} samples (ideal 256)")
    print(f"{'q':>3}  {'ChaCha20':>9}  {'Choro-02':>9}")
    for q in range(a.qmax + 1):
        print(f"{q:>3}  {res['chacha'][q]:9.2f}  {res['choro'][q]:9.2f}")
    for key in ("chacha", "choro"):
        first = next((q for q in range(a.qmax + 1) if res[key][q] >= a.threshold), None)
        print(f"{CIPHERS[key].name}: first q with mean >= {a.threshold:g}: {first}")


if __name__ == "__main__":
    main()
