#!/usr/bin/env python3
"""
choro_analysis.py - single-file reference implementation and cryptanalysis
harness for the Choro-02 stream cipher found in libharpia.so, with ChaCha20
as a control throughout.

Ship this one file.  Nothing else is needed.

  Dependencies : Python 3.8+.  numpy is required only for the sampling
                 experiments; `selftest`, `constants` and `iso` run on the
                 standard library alone.
  Provenance   : the cipher definition was recovered by reverse-engineering the
                 aarch64 build of libharpia.so and is verified byte-for-byte
                 against it.  `selftest` re-checks that here, from embedded
                 known-answer vectors taken from the binary -- run it first on
                 any new machine before spending CPU on the analysis.

USAGE

    python3 choro_analysis.py selftest     # verify the cipher definition (do this first)
    python3 choro_analysis.py constants    # RX-difference weight of the constants
    python3 choro_analysis.py iso          # is the wiring a relabelling of ChaCha's?
    python3 choro_analysis.py avalanche    # bit diffusion vs round count
    python3 choro_analysis.py rxscan       # RX non-randomness over all rotations
    python3 choro_analysis.py weakkeys     # rotation-fixed key classes
    python3 choro_analysis.py rxdelta      # hill-climb the attacker-chosen RX difference
    python3 choro_analysis.py all          # everything, in order

Sampling subcommands take --n (samples) and --seed.  Defaults are sized for a
laptop; on a server try --n 8388608 or more.

WHAT CHORO-02 IS

ChaCha-shaped -- 16 x uint32 state, quarter-rounds, 64-byte blocks, feed-forward
add -- but not ChaCha20 and not a relabelling of it (see `iso`).  It differs in
constants, state layout, rotation amounts (28/15/7/8), round count (16 vs 20),
and wiring: its quarter-rounds chain into one another rather than forming two
disjoint layers.

WHAT THE RX EXPERIMENTS MEASURE

A rotational-XOR (RX) pair is (S, S') with S' = (S <<< g) ^ D.  XOR and rotation
commute with <<<g exactly; addition does so with probability
(1/4)(1 + 2^(g-n) + 2^-g + 2^-n), i.e. 2^-1.415 at g=1 and 2^-1.678 at g=2.
Constants do not appear rotated in both states, so each contributes a *forced*
RX-difference c ^ (c <<< g); `constants` tabulates those.

rx_nonrandomness() builds such a pair, runs r quarter-rounds, and reports
    sum over the 512 output bits of (1 - H(p_bit))
i.e. bits of detectable non-randomness in the output RX-difference.  512 means
fully deterministic, 0 means no per-bit bias survives.

TWO WAYS TO MISREAD THE OUTPUT

(a) A small absolute reading is NOT zero.  The statistic's pure-noise
    expectation is ~369/N -- about 0.00009 at N=2^22 -- so a reading of 0.005
    is ~60x the floor and a real effect even though it rounds to "0.01".
    Every table prints the multiple of the floor for this reason.  An earlier
    version of this file printed two decimals and hid exactly such a signal
    at 10 quarter-rounds.
(b) A reading at the floor is not proof of absence -- see the next paragraph.

CAVEAT -- READ BEFORE QUOTING A NUMBER

This is a per-bit bias test with N samples, so it goes blind below roughly
1/sqrt(N) per bit -- about 2^-10 at N=2^20.  A reading of 0.00 means "no bias
detectable at this sample size", NOT "no bias".  A trail at 2^-40 is invisible
here and would still be an interesting result.  Use this to rule out cheap wins
and calibrate the margin; use an SMT characteristic search (e.g. CASCADA, which
supports RX-differences directly) for an actual bound.

KNOWN RESULTS FROM THIS HARNESS (N=2^21)

  * Detectable RX structure dies between 8 and 12 quarter-rounds for Choro,
    versus 4 to 8 for ChaCha.  Choro runs 64 QRs, ChaCha20 runs 80, so the
    rotational margins are roughly 6x and 13x -- Choro's is about half.
  * g=1 and g=31 are the strongest rotations, not g=2, despite g=2 having the
    friendliest constants.  Addition probability dominates.
  * Rotation-fixed key classes give no useful advantage; three of the four
    constants are not fixed by the rotation, so the initial RX-difference is
    nonzero regardless of the key.
  * Hill-climbing the attacker-chosen difference finds nothing.
"""

import argparse
import itertools
import math
import struct
import sys

# ============================================================== cipher data

CHORO_ROT = (28, 15, 7, 8)
CHORO_ORDER = [(0, 1, 2, 3), (0, 4, 8, 12), (5, 6, 7, 4), (5, 9, 13, 1),
               (10, 11, 8, 9), (10, 14, 2, 6), (15, 12, 13, 14), (15, 3, 7, 11)]
CHORO_CONST = {5: 0x55555555, 6: 0xA5555555, 9: 0xA9555555, 10: 0x2AAD5555}
CHORO_KEY_SLOT = [3, 7, 11, 15, 12, 13, 14, 2]   # key word j -> state slot
CHORO_VAR_SLOT = [0, 1, 4, 8]                    # counter / nonce slots
CHORO_DOUBLEROUNDS = 8                           # 64 quarter-rounds

CHACHA_ROT = (16, 12, 8, 7)
CHACHA_ORDER = [(0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
                (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)]
CHACHA_CONST = {0: 0x61707865, 1: 0x3320646E, 2: 0x79622D32, 3: 0x6B206574}
CHACHA_KEY_SLOT = list(range(4, 12))
CHACHA_VAR_SLOT = [12, 13, 14, 15]
CHACHA_DOUBLEROUNDS = 10                         # 80 quarter-rounds

M32 = 0xFFFFFFFF

# ============================ pure-Python reference (no numpy) ==============

def _rotl(v, n):
    return ((v << n) | (v >> (32 - n))) & M32


def _qr(x, a, b, c, d, rots):
    r1, r2, r3, r4 = rots
    x[a] = (x[a] + x[b]) & M32; x[d] = _rotl(x[d] ^ x[a], r1)
    x[c] = (x[c] + x[d]) & M32; x[b] = _rotl(x[b] ^ x[c], r2)
    x[a] = (x[a] + x[b]) & M32; x[d] = _rotl(x[d] ^ x[a], r3)
    x[c] = (x[c] + x[d]) & M32; x[b] = _rotl(x[b] ^ x[c], r4)


def choro_block(state):
    """Permute a 16-word state and serialise the 64-byte keystream block."""
    x = list(state)
    for _ in range(CHORO_DOUBLEROUNDS):
        for g in CHORO_ORDER:
            _qr(x, *g, rots=CHORO_ROT)
    return struct.pack("<16I", *[(x[i] + state[i]) & M32 for i in range(16)])


def choro_setup(key, nonce, counter, ietf):
    """Initial state.  Slot map:
        0 counter lo          8  nonce[1] / ietf nonce[2]
        1 nonce[0] / n[1]     9  const
        2 key[7]             10  const
        3 key[0]             11  key[2]
        4 counter hi / n[0]  12  key[4]
        5 const              13  key[5]
        6 const              14  key[6]
        7 key[1]             15  key[3]
    """
    if len(key) != 32:
        raise ValueError("key must be 32 bytes")
    if len(nonce) != (12 if ietf else 8):
        raise ValueError("nonce must be %d bytes" % (12 if ietf else 8))
    k = struct.unpack("<8I", key)
    s = [0] * 16
    for i, c in CHORO_CONST.items():
        s[i] = c
    s[2], s[3], s[7], s[11] = k[7], k[0], k[1], k[2]
    s[12], s[13], s[14], s[15] = k[4], k[5], k[6], k[3]
    if ietf:
        n = struct.unpack("<3I", nonce)
        s[0] = counter & M32
        s[4], s[1], s[8] = n
    else:
        n = struct.unpack("<2I", nonce)
        s[0] = counter & M32
        s[4] = (counter >> 32) & M32
        s[1], s[8] = n
    return s


def choro_xor_ic(data, key, nonce, counter=0, ietf=False):
    s = choro_setup(key, nonce, counter, ietf)
    out = bytearray(len(data))
    for off in range(0, len(data), 64):
        ks = choro_block(s)
        chunk = data[off:off + 64]
        out[off:off + len(chunk)] = bytes(a ^ b for a, b in zip(chunk, ks))
        # Counter increment as the reference does it: word 0, carry into word 4.
        # Shared by both variants, so an IETF overflow bleeds into nonce word 0.
        s[0] = (s[0] + 1) & M32
        if s[0] == 0:
            s[4] = (s[4] + 1) & M32
    return bytes(out)


# Known-answer vectors extracted from libharpia.so.
# (key_hex, nonce_hex, initial_counter, length, keystream_hex)
KAT = [
    ("00" * 32, "00" * 8, 0, 64,
     "b2b05f232dc5cf3e9c4dbdd4fc3aab12153aacd9ba32af8c71b9a4d20d8d578e"
     "f2f0871ee73cdabb4e8b27c94f9c13b629f7388b4e78625376d29fc6917177ec"),
    ("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
     "0001020304050607", 0, 128,
     "8d37573f1b842d374771fe79b9d3f021fb1902b780c5f99da2aa1ad92fccc843"
     "2b3a44eabb8f25e2f0ee0dff2998a355998e04647d2d9a7cb68679e4001c74b7"
     "86037a50ecac8e42690127258b7901573f10ebe2edba90cd7829a11bebbe510e"
     "c6e3a25ed6dc16cabace6e6f73925e7c301dd70b19efd57ca14ab5b06af4aa99"),
    ("ff" * 32, "00" * 8, 0xFFFFFFFF, 128,
     "344992baf38a5c4f3f34b71445d69f48d18f73933fc71bfa9ac1b2c47ba1095f"
     "4d31bb97b16ad97513f67a980fb9a4248ce57c05a06c32ac36661c97407378a4"
     "a02ae80aff285852c25def23bf7acc10c851dd3b5b7a90f06e7aef28e484d212"
     "2519dc191a429170d2f83805b204212450b87a81d181cb9fbe5aae403ec981da"),
    ("8f3b1c5a7d2e4906b1c8d05f3a7e2941cc5d8b0a6f1e3d72905ab4c6178e2f30",
     "0123456789abcdef", 0x123456789, 70,
     "bf915f3e5b181e41928558af1a33fd32fc1d9f7d6451aa8a080b335a921a2b6b"
     "7d2ed609081a72e629bd2522c7f7b716d511d6244fce04f4008069a44f2f1bfd"
     "3a543d273b6b"),
]
KAT_IETF = [
    ("00" * 32, "00" * 12, 0, 64,
     "b2b05f232dc5cf3e9c4dbdd4fc3aab12153aacd9ba32af8c71b9a4d20d8d578e"
     "f2f0871ee73cdabb4e8b27c94f9c13b629f7388b4e78625376d29fc6917177ec"),
    ("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
     "000102030405060708090a0b", 7, 65,
     "4ce04869fa91be29b1d02f723a9922464173a1a2bdc341732de9ee57d196bda2"
     "cd4b03d83704dd4ec3f58195ee947869b1277ac73879b8ffb5199a0360d6657a"
     "f5"),
    ("a5" * 32, "000000090000004a00000000", 1, 114,
     "af339385dd5d9cde501dc34026f1c87d9da0723de1d64abd539f9486981878708727"
     "a1821b6c3f03bf04225d5b1e5fa1d049185ef7ed68655589714af76aa7def0517bc9"
     "6de50376ecedd8aadcd06c5674f4526e387e3fa1314bc94ce3acf8137435a1cfbfec"
     "6b4494353da42c730901dd7b"),
]


def cmd_selftest(args):
    ok = 0
    for ietf, vecs in ((False, KAT), (True, KAT_IETF)):
        for kh, nh, ic, ln, want in vecs:
            got = choro_xor_ic(bytes(ln), bytes.fromhex(kh), bytes.fromhex(nh),
                               ic, ietf).hex()
            if got != want:
                print("FAIL (%s, ic=%d, len=%d)\n  got  %s\n  want %s"
                      % ("ietf" if ietf else "orig", ic, ln, got, want))
                return 1
            ok += 1
    # Partial blocks must agree with full ones, and XOR must be an involution.
    key, nonce = bytes(range(32)), bytes(range(8))
    full = choro_xor_ic(bytes(256), key, nonce)
    for cut in (1, 63, 64, 65, 191, 192):
        assert choro_xor_ic(bytes(cut), key, nonce) == full[:cut]
    msg = bytes(range(256)) * 2
    assert choro_xor_ic(choro_xor_ic(msg, key, nonce), key, nonce) == msg
    ok += 2
    print("%d/%d checks passed -- cipher definition matches libharpia.so" % (ok, ok))
    return 0


# ==================== structural analysis (no numpy needed) =================

def _hw(x):
    return bin(x).count("1")


def cmd_constants(args):
    print("RX-difference c ^ (c <<< g) forced by each cipher's constants.")
    print("Lower total = the constants do less to break rotational symmetry.\n")
    print(" g | Choro-02 weights      sum | ChaCha20 weights       sum | zero")
    for g in range(1, 32):
        dc = [_hw(c ^ _rotl(c, g)) for c in CHORO_CONST.values()]
        da = [_hw(c ^ _rotl(c, g)) for c in CHACHA_CONST.values()]
        print("%2d | %-21s %3d | %-21s %3d | %d"
              % (g, dc, sum(dc), da, sum(da), dc.count(0)))
    print("\nThe low even-g totals for Choro look damning, but see `rxscan`:")
    print("g=1 still wins in practice, because addition is friendlier there.")
    return 0


def cmd_iso(args):
    print("Question: does some permutation pi of the 16 state words turn Choro's")
    print("quarter-round wiring into ChaCha's?  If so, ChaCha's differential")
    print("literature transfers and only rotations/constants differ.\n")
    c1, c2 = CHORO_ORDER[0], CHORO_ORDER[1]
    shared = sorted(set(c1) & set(c2))
    print("Choro's dataflow forces the order: only %s has no dependency, and" % (c1,))
    print("only %s is enabled after it.  They share word %d.\n" % (c2, shared[0]))
    print("In ChaCha every diagonal QR meets every column QR, so all four columns")
    print("precede all four diagonals in any valid order -- the first four QRs are")
    print("pairwise disjoint.  Choro's first two are not, and disjointness is")
    print("preserved by any relabelling.\n")
    found = 0
    cols, diags = CHACHA_ORDER[:4], CHACHA_ORDER[4:]
    for pc in itertools.permutations(cols):
        for pd in itertools.permutations(diags):
            pi, ok = {}, True
            for cq, tq in zip(CHORO_ORDER, list(pc) + list(pd)):
                for src, dst in zip(cq, tq):
                    if pi.setdefault(src, dst) != dst:
                        ok = False
                        break
                if not ok:
                    break
            if ok and len(set(pi.values())) == 16:
                found += 1
    print("Brute force over all %d valid ChaCha execution orders: %d relabellings."
          % (24 * 24, found))
    print("\nConclusion: NOT isomorphic.  Choro's round is a chained structure,")
    print("not two disjoint layers.  ChaCha trail results do not carry over; any")
    print("differential bound must be derived from scratch.  If you take this to")
    print("an SMT search, model the round as written -- do not reuse a ChaCha")
    print("model with substituted parameters.")
    return 0


# ======================= sampling experiments (numpy) =======================

np = None


def _need_numpy():
    global np
    if np is None:
        try:
            import numpy
        except ImportError:
            sys.exit("This subcommand needs numpy:  pip install numpy\n"
                     "(selftest, constants and iso run without it.)")
        np = numpy
    return np


def _vrotl(x, n):
    n = int(n) % 32
    if n == 0:
        return x.copy()
    u = np.uint32
    return ((x << u(n)) | (x >> u(32 - n))).astype(u)


def _vqr(x, g, rots):
    a, b, c, d = g
    r1, r2, r3, r4 = rots
    x[a] = x[a] + x[b]; x[d] = _vrotl(x[d] ^ x[a], r1)
    x[c] = x[c] + x[d]; x[b] = _vrotl(x[b] ^ x[c], r2)
    x[a] = x[a] + x[b]; x[d] = _vrotl(x[d] ^ x[a], r3)
    x[c] = x[c] + x[d]; x[b] = _vrotl(x[b] ^ x[c], r4)


def permute(state, nqr, order, rots):
    x = [w.copy() for w in state]
    for i in range(nqr):
        _vqr(x, order[i % len(order)], rots)
    return x


def build_state(n, rng, consts, key_slots, var_slots, keyvals=None):
    u = np.uint32
    x = [np.zeros(n, u) for _ in range(16)]
    for i, c in consts.items():
        x[i][:] = u(c)
    for j, s in enumerate(key_slots):
        x[s][:] = (u(keyvals[j]) if keyvals is not None
                   else rng.integers(0, 1 << 32, n, dtype=np.uint32))
    for s in var_slots:
        x[s][:] = rng.integers(0, 1 << 32, n, dtype=np.uint32)
    return x


_BITTAB = None


def _bit_counts(w):
    """Per-bit 1-counts of a uint32 array, via byte histograms.

    ~5x faster than 32 separate masked means: 4 bincount passes per word
    instead of 32 shift/and/mean passes.  Exact, not approximate.
    """
    global _BITTAB
    if _BITTAB is None:
        _BITTAB = np.array([[(v >> b) & 1 for b in range(8)]
                            for v in range(256)], dtype=np.int64)
    bb = w.view(np.uint8).reshape(-1, 4)          # little-endian byte lanes
    cnt = np.empty(32, np.int64)
    for k in range(4):
        cnt[8 * k:8 * k + 8] = np.bincount(bb[:, k], minlength=256) @ _BITTAB
    return cnt


def bits_of_nonrandomness(diff_words, n=None):
    """Sum over the 512 output bits of (1 - H(p_bit))."""
    if n is None:
        n = len(diff_words[0])
    total = 0.0
    for w in diff_words:
        p = np.clip(_bit_counts(w) / n, 1e-12, 1 - 1e-12)
        total += float(np.sum(1.0 + p * np.log2(p) + (1 - p) * np.log2(1 - p)))
    return total


def rx_nonrandomness(spec, n, nqr, gamma, delta=None, keyvals=None, seed=0,
                     zero_slots=()):
    """Bits of non-randomness (of 512) in the RX-difference after nqr QRs.

    zero_slots: counter/nonce slots pinned to 0 instead of sampled.  A zero
    word makes its first addition carry-free, hence RX-transparent with
    probability 1 -- which is why this amplifies the effect so sharply.  The
    slots are attacker-chosen (0 = counter lo, 1/4/8 = nonce / counter hi), so
    this is a chosen-nonce setting.  Keep at least one slot free or there is no
    randomness left to measure.

    Measured at 10 QRs, gamma=1, N=2^22: a rotation-fixed key with k7=0 reads
    ~52x the noise floor with a random nonce and ~1140x with slots 1,4,8 zero
    -- but 1.0x at 11 QRs either way, and 1.0x for a non-rotation-fixed key.
    """
    _need_numpy()
    order, rots, consts, kslots, vslots = spec
    rng = np.random.default_rng(seed)
    s = build_state(n, rng, consts, kslots, vslots, keyvals)
    for slot in zero_slots:
        s[slot][:] = 0
    sp = [_vrotl(w, gamma) for w in s]
    for i, c in consts.items():
        sp[i][:] = np.uint32(c)               # constants are not rotated
    if delta is not None:
        for j, slot in enumerate(vslots):
            sp[slot] = (sp[slot] ^ np.uint32(delta[j])).astype(np.uint32)
    a = permute(s, nqr, order, rots)
    b = permute(sp, nqr, order, rots)
    return bits_of_nonrandomness(
        [(b[i] ^ _vrotl(a[i], gamma)).astype(np.uint32) for i in range(16)])


CHORO = (CHORO_ORDER, CHORO_ROT, CHORO_CONST, CHORO_KEY_SLOT, CHORO_VAR_SLOT)
CHACHA = (CHACHA_ORDER, CHACHA_ROT, CHACHA_CONST, CHACHA_KEY_SLOT, CHACHA_VAR_SLOT)


def cmd_avalanche(args):
    _need_numpy()
    u = np.uint32
    rng = np.random.default_rng(args.seed)
    n = args.n
    print("Mean output bits changed by a single input bit flip (ideal 256 of 512).\n")
    print(" double-rounds | Choro-02 | ChaCha20")
    for dr in range(1, 6):
        row = []
        for order, rots in ((CHORO_ORDER, CHORO_ROT), (CHACHA_ORDER, CHACHA_ROT)):
            s = [rng.integers(0, 1 << 32, n, dtype=np.uint32) for _ in range(16)]
            t = [w.copy() for w in s]
            wi = rng.integers(0, 16, n)
            bi = rng.integers(0, 32, n)
            for w in range(16):
                sel = wi == w
                t[w][sel] = (t[w][sel] ^ (u(1) << bi[sel].astype(u))).astype(u)
            a = permute(s, 8 * dr, order, rots)
            b = permute(t, 8 * dr, order, rots)
            tot = np.zeros(n, np.int64)
            for i in range(16):
                d = (a[i] ^ b[i]).astype(u)
                for k in range(32):
                    tot += ((d >> u(k)) & u(1)).astype(np.int64)
            row.append(tot.mean())
        print("      %d        | %8.1f | %8.1f" % (dr, row[0], row[1]))
    return 0


def cmd_rxscan(args):
    print("RX non-randomness after %d quarter-rounds, delta=0, random keys, N=2^%.1f"
          % (args.qr, math.log2(args.n)))
    print("(512 = deterministic, 0 = nothing detectable at this sample size)\n")
    print("  (gamma and 32-gamma are mirror images and agree to within noise,")
    print("   so only 1..16 is scanned -- use --full to check both halves)\n")
    rows = []
    top = 32 if getattr(args, "full", False) else 17
    for g in range(1, top):
        v = rx_nonrandomness(CHORO, args.n, args.qr, g, seed=args.seed)
        rows.append((v, g))
        mirror = "" if g in (16,) or top == 32 else "   (= gamma %d)" % (32 - g)
        print("  gamma=%2d : %9.5f bits (%5.0fx floor)%s"
              % (g, v, v / (369.0 / args.n), mirror))
    print("\n  strongest: " + ", ".join("g=%d (%.2f)" % (g, v)
                                        for v, g in sorted(rows, reverse=True)[:4]))
    return 0


def cmd_weakkeys(args):
    g = args.gamma
    period = math.gcd(g, 32)
    fixed = sorted({sum(((v >> (i % period)) & 1) << i for i in range(32))
                    for v in range(1 << period)})
    print("gamma=%d.  Key words fixed by the rotation: %d of them%s"
          % (g, len(fixed),
             (" -- " + ", ".join("0x%08X" % v for v in fixed[:4])
              + (", ..." if len(fixed) > 4 else "")) if fixed else ""))
    print("A key built only from these is unchanged by the rotation, so both")
    print("states share it and the distinguisher becomes single-key.\n")
    qrs = [int(q) for q in args.qrs.split(",")]
    zslots = _parse_slots(args.zero_slots)
    if zslots:
        print("counter/nonce slots pinned to zero: %s\n" % (sorted(zslots),))
    floor = 369.0 / args.n
    print("Noise floor of this statistic is ~369/N = %.6f at N=%d." % (floor, args.n))
    print("Readings are shown as a multiple of it: 1x means indistinguishable")
    print("from no bias.  Above ~10x is a real, key-dependent effect -- do NOT")
    print("read a small absolute number as zero.\n")
    print("%-26s %s" % ("key", "  ".join("%16dQR" % q for q in qrs)))
    rng = __import__("random").Random(args.seed)
    cases = [("random (baseline)", None)]
    for v in fixed[:6]:
        cases.append(("all 0x%08X" % v, [v] * 8))
    for i in range(args.extra):
        cases.append(("mixed fixed #%d" % i, [rng.choice(fixed) for _ in range(8)]))
    for name, kv in cases:
        vals = [rx_nonrandomness(CHORO, args.n, q, g, keyvals=kv, seed=args.seed,
                                 zero_slots=zslots) for q in qrs]
        print("%-26s %s" % (name, "  ".join("%9.5f (%4.0fx)" % (v, v / floor)
                                            for v in vals)))
    print("\nChoro runs %d quarter-rounds in total." % (8 * CHORO_DOUBLEROUNDS))
    return 0


def _parse_slots(spec):
    """Parse --zero-slots, e.g. "1,4,8"."""
    if not spec:
        return ()
    slots = tuple(int(x) for x in spec.split(","))
    bad = [s for s in slots if s not in CHORO_VAR_SLOT]
    if bad:
        raise SystemExit("--zero-slots: " + repr(bad) + " is not a counter/nonce "
                         "slot; choose from " + repr(CHORO_VAR_SLOT))
    if len(set(slots)) >= len(CHORO_VAR_SLOT):
        raise SystemExit("--zero-slots: leave at least one of "
                         + repr(CHORO_VAR_SLOT)
                         + " free, or there is no randomness left to measure")
    return slots


def cmd_keysweep(args):
    """Sweep every key built from rotation-fixed words and cluster the results.

    This is what characterises the weak-key class: at gamma=1 the all-zero key
    and F00F00F0 both read ~60x the noise floor at 10 quarter-rounds while
    all-ones reads ~4x, so the effect depends on the PATTERN across key slots,
    not on how many zero words there are.  This sweep finds the pattern.
    """
    g = args.gamma
    period = math.gcd(g, 32)
    fixed = sorted({sum(((v >> (i % period)) & 1) << i for i in range(32))
                    for v in range(1 << period)})
    total = len(fixed) ** 8
    floor = 369.0 / args.n
    print("gamma=%d, %d quarter-rounds, N=%d, noise floor %.6f"
          % (g, args.qr, args.n, floor))
    print("%d rotation-fixed words -> %d keys in the class." % (len(fixed), total))

    if total > args.max_keys:
        rng = __import__("random").Random(args.seed)
        keys = [[rng.choice(fixed) for _ in range(8)] for _ in range(args.max_keys)]
        print("Sampling %d of them (raise --max-keys to widen).\n" % args.max_keys)
    else:
        keys = [list(k) for k in itertools.product(fixed, repeat=8)]
        print("Sweeping all of them.\n")

    sym = {v: c for v, c in zip(fixed, "0FABCDEFGHIJKLMN")}
    rows = []
    for i, kv in enumerate(keys):
        v = rx_nonrandomness(CHORO, args.n, args.qr, g, keyvals=kv, seed=args.seed,
                             zero_slots=_parse_slots(args.zero_slots))
        rows.append((v / floor, "".join(sym[w] for w in kv), kv))
        if args.progress and i % 16 == 15:
            print("  ... %d/%d" % (i + 1, len(keys)), flush=True)
    rows.sort(reverse=True)

    print("strongest 12:")
    for r, tag, _ in rows[:12]:
        print("   %s  %7.0fx" % (tag, r))
    print("weakest 4:")
    for r, tag, _ in rows[-4:]:
        print("   %s  %7.0fx" % (tag, r))

    hi = [r for r in rows if r[0] >= args.cut]
    print("\n%d of %d keys are >= %gx floor." % (len(hi), len(rows), args.cut))
    if hi and len(hi) < len(rows):
        print("Per-slot composition of that group (key word j -> state slot %s):"
              % (CHORO_KEY_SLOT,))
        for j in range(8):
            counts = {}
            for _, tag, kv in hi:
                counts[sym[kv[j]]] = counts.get(sym[kv[j]], 0) + 1
            spread = ", ".join("%s:%d" % kvp for kvp in sorted(counts.items()))
            flag = "  <-- fixed" if len(counts) == 1 else ""
            print("   k%d (slot %2d): %s%s" % (j, CHORO_KEY_SLOT[j], spread, flag))
        print("\nA slot marked 'fixed' takes the same value in every strong key:")
        print("that is the structure driving the distinguisher.")
    return 0


def cmd_wordsweep(args):
    """Vary ONE key word over structured values, holding the others random.

    `keysweep` showed that inside the rotation-fixed class k7 (state slot 2) is
    the discriminator, but k7=0 with the other words random is only worth a few
    times the noise floor.  The open question is whether the real condition is
    about the HIGH BITS of that word: holding k0..k6 fixed, the values 0, 1, 3
    and 0xFFFF all read alike while 0x80000000 and 0xFFFFFFFF do not.  If the
    reading tracks the position of the highest set bit, the weak-key class has
    density ~2^-k rather than being a handful of keys, which is the difference
    between a curiosity and a result.

    Averages over several independent random bases, because a single base
    contributes its own offset and would otherwise be mistaken for signal.
    Use --word to check that the effect is specific to k7 and not generic.
    """
    floor = 369.0 / args.n
    rng = __import__("random").Random(args.base_seed)
    bases = [[rng.getrandbits(32) for _ in range(8)] for _ in range(args.bases)]

    def measure(value):
        acc = 0.0
        for base in bases:
            kv = list(base)
            kv[args.word] = value
            for s in range(args.seeds):
                acc += rx_nonrandomness(CHORO, args.n, args.qr, args.gamma,
                                        keyvals=kv, seed=args.seed + s)
        return acc / (len(bases) * args.seeds) / floor

    print("gamma=%d, %d quarter-rounds, N=%d, noise floor %.6f"
          % (args.gamma, args.qr, args.n, floor))
    others = ", ".join("k%d" % j for j in range(8) if j != args.word)
    print("varying key word k%d (state slot %d); %s random; averaged over"
          % (args.word, CHORO_KEY_SLOT[args.word], others))
    print("%d bases x %d seeds.  Readings are multiples of the noise floor.\n"
          % (args.bases, args.seeds))

    print("low bits set -- 2^j - 1 (tests 'top 32-j bits are zero'):")
    lowbits = []
    for j in list(range(0, 33, args.step)):
        v = (1 << j) - 1 if j else 0
        r = measure(v & 0xFFFFFFFF)
        lowbits.append((j, r))
        bar = "#" * min(60, int(r))
        print("   j=%2d  0x%08X  %7.1fx  %s" % (j, v & 0xFFFFFFFF, r, bar), flush=True)

    print("\nsingle bit set -- 2^j (tests which bit position breaks it):")
    for j in list(range(0, 32, args.step)):
        r = measure(1 << j)
        print("   j=%2d  0x%08X  %7.1fx  %s"
              % (j, 1 << j, r, "#" * min(60, int(r))), flush=True)

    ctrl = [measure(rng.getrandbits(32)) for _ in range(3)]
    print("\nrandom controls for the same word: %s"
          % ", ".join("%.1fx" % c for c in ctrl))

    strong = [j for j, r in lowbits if r >= args.cut]
    if strong and len(strong) < len(lowbits):
        k = 32 - max(strong)
        print("\nStrongest readings persist up to j=%d, i.e. while the top %d bits"
              % (max(strong), k))
        print("of k%d are zero.  If that holds up, the class has density ~2^-%d."
              % (args.word, k))
        print("Confirm by re-running with more --bases before believing it.")
    else:
        print("\nNo clean cut-off at %gx: the effect is not a simple high-bit"
              % args.cut)
        print("condition on this word, or N is too small to separate the levels.")
    return 0


def cmd_rxdelta(args):
    g, qr = args.gamma, args.qr
    best = [0, 0, 0, 0]
    bv = rx_nonrandomness(CHORO, args.n, qr, g, delta=best, seed=args.seed)
    print("Hill-climbing the attacker-chosen RX-difference in slots %s."
          % (CHORO_VAR_SLOT,))
    print("gamma=%d, %d quarter-rounds, %d steps.  delta=0 baseline: %.2f bits\n"
          % (g, qr, args.steps, bv))
    rng = __import__("random").Random(args.seed + 1)
    for _ in range(args.steps):
        cand = list(best)
        cand[rng.randrange(4)] ^= 1 << rng.randrange(32)
        v = rx_nonrandomness(CHORO, args.n, qr, g, delta=cand, seed=args.seed)
        if v > bv + 1e-9:
            best, bv = cand, v
    print("best delta: [%s] -> %.2f bits"
          % (", ".join("0x%08X" % d for d in best), bv))
    return 0


def cmd_all(args):
    for name, fn in (("selftest", cmd_selftest), ("constants", cmd_constants),
                     ("iso", cmd_iso), ("avalanche", cmd_avalanche),
                     ("rxscan", cmd_rxscan), ("weakkeys", cmd_weakkeys),
                     ("rxdelta", cmd_rxdelta)):
        print("\n" + "=" * 72 + "\n== %s\n" % name + "=" * 72)
        rc = fn(args)
        if rc:
            return rc
    return 0


def main():
    p = argparse.ArgumentParser(
        description="Choro-02 reference implementation and cryptanalysis harness.",
        epilog="Run `selftest` first on any new machine.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def sampling(sp, n):
        sp.add_argument("--n", type=int, default=n, help="samples (default %d)" % n)
        sp.add_argument("--seed", type=int, default=0)
        return sp

    sub.add_parser("selftest").set_defaults(func=cmd_selftest)
    sub.add_parser("constants").set_defaults(func=cmd_constants)
    sub.add_parser("iso").set_defaults(func=cmd_iso)
    sampling(sub.add_parser("avalanche"), 1 << 16).set_defaults(func=cmd_avalanche)

    s = sampling(sub.add_parser("rxscan"), 1 << 19)
    s.add_argument("--qr", type=int, default=8)
    s.add_argument("--full", action="store_true",
                   help="scan all 31 rotations instead of the 16 distinct ones")
    s.set_defaults(func=cmd_rxscan)

    s = sampling(sub.add_parser("weakkeys"), 1 << 20)
    s.add_argument("--gamma", type=int, default=1)
    s.add_argument("--qrs", default="4,8,12,16,20")
    s.add_argument("--extra", type=int, default=3)
    s.add_argument("--zero-slots", default="",
                   help='comma-separated counter/nonce slots to pin to 0, e.g. 1,4,8 (attacker-chosen; choose from [0, 1, 4, 8])')
    s.set_defaults(func=cmd_weakkeys)

    s = sampling(sub.add_parser("keysweep"), 1 << 20)
    s.add_argument("--gamma", type=int, default=1)
    s.add_argument("--qr", type=int, default=10)
    s.add_argument("--cut", type=float, default=20.0,
                   help="multiple of the noise floor counted as 'strong'")
    s.add_argument("--max-keys", type=int, default=512)
    s.add_argument("--progress", action="store_true")
    s.add_argument("--zero-slots", default="",
                   help='comma-separated counter/nonce slots to pin to 0, e.g. 1,4,8 (attacker-chosen; choose from [0, 1, 4, 8])')
    s.set_defaults(func=cmd_keysweep)

    s = sampling(sub.add_parser("wordsweep"), 1 << 22)
    s.add_argument("--word", type=int, default=7, choices=range(8),
                   help="which key word to vary (default 7 = state slot 2)")
    s.add_argument("--gamma", type=int, default=1)
    s.add_argument("--qr", type=int, default=10)
    s.add_argument("--bases", type=int, default=4,
                   help="independent random values for the other 7 words")
    s.add_argument("--seeds", type=int, default=1, help="sample seeds per base")
    s.add_argument("--step", type=int, default=1, help="stride over bit positions")
    s.add_argument("--base-seed", type=int, default=11)
    s.add_argument("--cut", type=float, default=8.0)
    s.set_defaults(func=cmd_wordsweep)

    s = sampling(sub.add_parser("rxdelta"), 1 << 19)
    s.add_argument("--gamma", type=int, default=1)
    s.add_argument("--qr", type=int, default=12)
    s.add_argument("--steps", type=int, default=200)
    s.set_defaults(func=cmd_rxdelta)

    s = sampling(sub.add_parser("all"), 1 << 18)
    s.add_argument("--gamma", type=int, default=1)
    s.add_argument("--qr", type=int, default=8)
    s.add_argument("--qrs", default="4,8,12,16,20")
    s.add_argument("--extra", type=int, default=2)
    s.add_argument("--steps", type=int, default=60)
    s.add_argument("--cut", type=float, default=20.0)
    s.add_argument("--max-keys", type=int, default=64)
    s.add_argument("--progress", action="store_true")
    s.add_argument("--word", type=int, default=7)
    s.add_argument("--bases", type=int, default=2)
    s.add_argument("--seeds", type=int, default=1)
    s.add_argument("--step", type=int, default=8)
    s.add_argument("--base-seed", type=int, default=11)
    s.add_argument("--zero-slots", default="",
                   help='comma-separated counter/nonce slots to pin to 0, e.g. 1,4,8 (attacker-chosen; choose from [0, 1, 4, 8])')
    s.set_defaults(func=cmd_all)

    args = p.parse_args()
    sys.exit(args.func(args) or 0)


if __name__ == "__main__":
    main()
