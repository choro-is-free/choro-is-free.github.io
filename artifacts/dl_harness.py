"""
dl_harness.py - forward single-bit differential evaluation of Choro-02 and
ChaCha20 under identical conditions (Table 3), in the style of Aumasson et
al. (FSE 2008).

Setting
  * input difference: one bit in one attacker-controlled word
    (Choro-02: words 0,1,4,8; ChaCha20: words 12,13,14,15) -> 128 differences
  * random keys and IVs, constants in place, no feed-forward
  * after q quarter-rounds, for every output bit (w, b) we estimate
        eps = 2 * Pr[output difference bit == 0] - 1
  * per q we report the largest |eps| over all 128 x 512 (input, output) pairs

Two phases, because the search maximises over 65,536 pairs:
  search   N = 2^log2n samples per difference; finds the best pair per q.
           The largest |eps| expected from noise alone is printed as `floor`.
  confirm  re-measures only the best pair per q on a FRESH seed with
           N = 2^log2n_confirm samples, so no multiple-testing penalty applies.
           Report the confirmed value.

Calibration: --calibrate measures ChaCha20's (13,13) -> (11,0) after 3 rounds
(12 QRs), the bias reported by Aumasson et al. (|eps| ~ 0.026-0.027).

    python3 dl_harness.py --calibrate --log2n 20
    python3 dl_harness.py --cipher both --qs 11,12,13,16 --log2n 20 --log2n-confirm 24

  Long searches can be split into independent parts (identical results):
    for i in 0 1 2 3; do python3 dl_harness.py --cipher choro --log2n 20 --part $i --parts 4; done
    python3 dl_harness.py --cipher choro --log2n 20 --report --log2n-confirm 24
"""
import argparse, math, time
import numpy as np
from arx_np import CIPHERS


def bitcounts(d):
    """d: (16, m) uint32 -> (16, 32) int64 counts of 1-bits per (word, bit)."""
    out = np.empty((16, 32), dtype=np.int64)
    for b in range(32):
        out[:, b] = ((d >> np.uint32(b)) & np.uint32(1)).sum(axis=1, dtype=np.int64)
    return out


def search(cipher, qs, n, seed, chunk=1 << 16, words=None, part=0, parts=1):
    """Accumulate difference-bit counts over the chunks assigned to `part`.

    Chunk i uses its own generator seeded by (seed, i), so a run split into
    parts gives exactly the same counts as a single run.
    Returns (diffs, qs, counts, samples).
    """
    words = words or cipher.FREE
    diffs = [(w, b) for w in words for b in range(32)]
    qs = sorted(qs); qmax = qs[-1]
    counts = np.zeros((len(diffs), len(qs), 16, 32), dtype=np.int64)
    nchunks = -(-n // chunk); samples = 0
    for ci in range(part, nchunks, parts):
        m = min(chunk, n - ci * chunk)
        rng = np.random.default_rng([seed, ci])
        base = cipher.random_states(m, rng)
        for di, (w, b) in enumerate(diffs):
            x = base.copy(); y = base.copy()
            y[w] ^= np.uint32(1) << np.uint32(b)
            k = 0
            for q in range(1, qmax + 1):
                cipher.qr(x, q); cipher.qr(y, q)
                if q == qs[k]:
                    counts[di, k] += bitcounts(x ^ y)
                    k += 1
        samples += m
    return diffs, qs, counts, samples


def confirm(cipher, q, din, dout, n, seed, chunk=1 << 18):
    (w, b), (ow, ob) = din, dout
    rng = np.random.default_rng(seed)
    ones = 0; done = 0
    while done < n:
        m = min(chunk, n - done)
        x = cipher.random_states(m, rng); y = x.copy()
        y[w] ^= np.uint32(1) << np.uint32(b)
        for r in range(1, q + 1):
            cipher.qr(x, r); cipher.qr(y, r)
        ones += int((((x[ow] ^ y[ow]) >> np.uint32(ob)) & np.uint32(1)).sum())
        done += m
    return 1.0 - 2.0 * ones / n


def noise_floor(n, tests):
    """Approximate expected max |eps| over `tests` independent null estimates."""
    return math.sqrt(2.0 * math.log(2.0 * tests)) / math.sqrt(n)


def fmt(e):
    return "0" if e == 0 else f"2^{math.log2(abs(e)):.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cipher", choices=["choro", "chacha", "both"], default="both")
    ap.add_argument("--qs", default="11,12,13,16")
    ap.add_argument("--log2n", type=int, default=18)
    ap.add_argument("--log2n-confirm", type=int, default=0,
                    help="0 = skip confirmation phase")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--part", type=int, default=None,
                    help="run only chunk subset PART of PARTS and save counts")
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--report", action="store_true",
                    help="merge saved parts instead of searching")
    a = ap.parse_args()
    n = 1 << a.log2n

    if a.calibrate:
        t0 = time.time()
        e = confirm(CIPHERS["chacha"], 12, (13, 13), (11, 0), n, a.seed)
        print(f"ChaCha20 (13,13)->(11,0) after 12 QR: eps = {e:+.4f} "
              f"(|eps| = {fmt(e)}), N = 2^{a.log2n}, sd ~ {fmt(1/math.sqrt(n))} "
              f"[{time.time()-t0:.0f}s]")
        return

    qs = sorted(int(s) for s in a.qs.split(","))
    keys = ["chacha", "choro"] if a.cipher == "both" else [a.cipher]
    for key in keys:
        c = CIPHERS[key]
        tag = f"counts_{key}_n{a.log2n}_s{a.seed}_q{'-'.join(map(str, qs))}"
        t0 = time.time()
        if a.part is not None:
            diffs, qs_s, counts, got = search(c, qs, n, a.seed, part=a.part, parts=a.parts)
            np.savez(f"{tag}_p{a.part}of{a.parts}.npz", counts=counts, samples=got)
            print(f"{c.name}: part {a.part}/{a.parts} done, {got} samples "
                  f"[{time.time()-t0:.0f}s]")
            continue
        if a.report:
            import glob
            files = sorted(glob.glob(f"{tag}_p*of*.npz"))
            counts = sum(np.load(f)["counts"] for f in files)
            got = sum(int(np.load(f)["samples"]) for f in files)
            assert got == n, f"have {got} of {n} samples; run the missing parts"
            diffs = [(w, b) for w in c.FREE for b in range(32)]; qs_s = qs
        else:
            diffs, qs_s, counts, got = search(c, qs, n, a.seed)
        eps = 1.0 - 2.0 * counts / n          # Pr[diff bit = 0] = (1 + eps)/2
        tests = len(diffs) * 512
        fl = noise_floor(n, tests)
        print(f"\n{c.name} ({c.TOTAL} QR): search N = 2^{a.log2n} per difference, "
              f"{tests} pairs per q, noise floor ~ {fmt(fl)}  [{time.time()-t0:.0f}s]")
        for k, q in enumerate(qs_s):
            e = eps[:, k]
            i = int(np.argmax(np.abs(e)))
            di, ow, ob = np.unravel_index(i, e.shape)
            best = float(e[di, ow, ob]); din = diffs[di]
            line = (f"  q={q:>2}: best |eps| = {fmt(best):>9}  "
                    f"{din} -> ({ow},{ob})")
            if abs(best) < 2 * fl:
                line += "  [near search noise floor: rely on confirm]"
            if a.log2n_confirm:
                nc = 1 << a.log2n_confirm
                ec = confirm(c, q, din, (int(ow), int(ob)), nc, a.seed + 1000 + q)
                sd = 1 / math.sqrt(nc)
                line += (f" | confirm N = 2^{a.log2n_confirm}: {fmt(ec)} "
                         f"({abs(ec)/sd:.1f} sd)")
            print(line, flush=True)


if __name__ == "__main__":
    main()
