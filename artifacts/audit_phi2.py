"""
audit_phi2.py - reproducible audit of the Choro "Phi2" full-round related-key
distinguisher.

The Choro permutation P (64 quarter-rounds) commutes exactly with
    Phi2 = A2^-1 o S^2
where S is the Salsa-style diagonal shift (r,c)->(r+1,c+1) of the 4x4 state and
A2 is the first four quarter-rounds. This yields, with probability 1, a pair of
distinct (key, nonce, counter) inputs whose 64-byte keystream blocks satisfy an
exact word relation:

    keystream2[j] == keystream1[ S2[j] ]   for j in {10, 11, 14, 15}

i.e. 128 output bits of state 2 are a fixed word-shuffle of state 1's, for every
such related pair, through all 64 rounds. This is a related-key property (the
two keys differ by a fixed nonlinear map, see NOTES); it is NOT a single-key
attack. It is a certificational structural flaw: a sound ARX design should have
no exact full-round symmetry of this kind.

This script (a) re-derives the relation on frozen test vectors using the
reference choro.py, and (b) if libharpia.so is available via the LIBHARPIA
env var, checks the SAME vectors against the shipped binary, closing the
"maybe the port is wrong" gap.

    python3 audit_phi2.py
    LIBHARPIA=/path/to/libharpia.so python3 audit_phi2.py

Requires choro.py in the same directory. The binary check additionally needs
ctypes and an arm64 (or matching-arch) libharpia.so.
"""
import os, struct, sys

import choro

# S^2 word permutation: keystream index -> source index it should equal.
S2 = [4*(((i//4)+2) % 4) + ((i % 4)+2) % 4 for i in range(16)]
PREDICTED = [10, 11, 14, 15]           # words of state 2 fixed by the relation

# Frozen test vectors (from choro_phi2_pairs.partner_for_key, which builds VALID
# Choro states carrying the constants, related by Phi2).
VECTORS = [
    {
        "k1": "7ba0f53da23156842086056337f1f5dbd76a905c5cbdd6ef1b999df0e006baf7",
        "n1": "86b4043abac0b412",
        "c1": 4986116595084252501,
        "k2": "4f7b22816f3763fa86b4043a55555555369de0b347b11c86a03e3245d1adf70b",
        "n2": "d35636838cb17cd0",
        "c2": 13216459141878598455,
        "ks1": [
            "530fd61a",
            "160fbfb4",
            "c25434c9",
            "6875eb82",
            "be70d3f5",
            "0aa6f925",
            "5941ba06",
            "f25fd9dc",
            "02d02512",
            "4f8cc3a3",
            "afcbed6b",
            "998b6cec",
            "f9e54c51",
            "51ac6474",
            "16862d3a",
            "7a2d0b0a"
        ],
        "ks2": [
            "9ea2a41f",
            "68296970",
            "98e9770a",
            "e17321ed",
            "76b2cca7",
            "2ba01b2e",
            "817479bd",
            "42573b56",
            "00b139e5",
            "10b6687d",
            "530fd61a",
            "160fbfb4",
            "3a736c10",
            "b7466097",
            "be70d3f5",
            "0aa6f925"
        ],
        "pred": [
            10,
            11,
            14,
            15
        ]
    },
    {
        "k1": "3cdc5cb8a3186892ae0fbe702e7626316d226a51925b07b39971d2ecb8f5bfa2",
        "n1": "26d38223d6e1778e",
        "c1": 7029469993648346453,
        "k2": "ce6dc43340715bdb26d38223555555554473bb8dc4fee2b3b7b18d61e136ea58",
        "n2": "d2e2aa6b64a0827b",
        "c2": 7807427226891605236,
        "ks1": [
            "b7946c22",
            "b328f30e",
            "02704e89",
            "b2190cf6",
            "36a21af0",
            "1ad9461c",
            "66f607ee",
            "abb1f359",
            "ce6c1fc9",
            "d386f6f1",
            "f25e1ce6",
            "d9ff1f47",
            "a0198e0a",
            "99e0d36c",
            "bf95234c",
            "1005c2cf"
        ],
        "ks2": [
            "f15ac6b5",
            "f5e9eb1a",
            "7565a9f4",
            "97365c14",
            "038d069e",
            "f272a53a",
            "4ac9865d",
            "15e55a6a",
            "255ebfa8",
            "265ae1d2",
            "b7946c22",
            "b328f30e",
            "a93a2100",
            "77ddfb23",
            "36a21af0",
            "1ad9461c"
        ],
        "pred": [
            10,
            11,
            14,
            15
        ]
    },
    {
        "k1": "9aef7f8c4871d2015f0db84d95fa22875cc1f6122e1dd61b52424aa96f728385",
        "n1": "92451b746ba99280",
        "c1": 13416608781147395413,
        "k2": "a5244667bfd84e8b92451b745555555589b3dc275ad9607a9a5e31ba4d6c53ea",
        "n2": "d36f6c3d1b1d465e",
        "c2": 17431181320174430312,
        "ks1": [
            "10c836b2",
            "156ee6a3",
            "bcce2b6e",
            "5304cfa5",
            "24ad347a",
            "5d0b3cbc",
            "a6321081",
            "b2393be2",
            "1c5a9ea1",
            "a9b744c8",
            "a92f1f3e",
            "930fb110",
            "8e2db497",
            "ab34602c",
            "04799452",
            "6496279c"
        ],
        "ks2": [
            "0a419352",
            "226aafc3",
            "0bcc0898",
            "834ba202",
            "edd2378e",
            "eed2d578",
            "818aee09",
            "960ef77d",
            "6e33aa4f",
            "a14fa6fe",
            "10c836b2",
            "156ee6a3",
            "1bad9e5d",
            "25767e03",
            "24ad347a",
            "5d0b3cbc"
        ],
        "pred": [
            10,
            11,
            14,
            15
        ]
    },
    {
        "k1": "ca8cdfecb4dcc7e1b1d9a2326c5d8276b94b82d17ed8861e83bc480d0e7a423d",
        "n1": "354c0e013049e553",
        "c1": 12600807372796810581,
        "k2": "4fc6d94e5586256d354c0e0155555555af04cc3224ea3d9a8b0fdfae353d9e06",
        "n2": "1bde4075ba240516",
        "c2": 2598822502444682762,
        "ks1": [
            "aa6a1097",
            "d3e6f73a",
            "5209a4b5",
            "97939f75",
            "f88cda50",
            "ecf6e504",
            "6fd9924f",
            "a6890663",
            "ac6fba3a",
            "eb560d6c",
            "1ed651bc",
            "110d2efc",
            "612d4303",
            "f963f63b",
            "3b7f2e5e",
            "a827695e"
        ],
        "ks2": [
            "c6775e63",
            "32eb54bb",
            "dcda182e",
            "d2579fac",
            "6fc97e2b",
            "e7dc7646",
            "6788e09c",
            "c67b22d6",
            "5e8a1e49",
            "86816008",
            "aa6a1097",
            "d3e6f73a",
            "d4293f39",
            "da7adf30",
            "f88cda50",
            "ecf6e504"
        ],
        "pred": [
            10,
            11,
            14,
            15
        ]
    }
]


def ks_reference(key, nonce, ctr):
    """64-byte keystream block via the reference port, as 16 LE words."""
    return list(struct.unpack("<16I",
                choro.stream_xor_ic(bytes(64), nonce, ctr, key)))


def ks_binary(lib, key, nonce, ctr):
    """Same, via the real libharpia.so exported stream function.
    Adjust the symbol/signature here if the build differs."""
    import ctypes
    out = (ctypes.c_ubyte * 64)()
    zero = (ctypes.c_ubyte * 64)()
    fn = lib.harpia_stream_choro_02_xor_ic       # (c, m, mlen, n, ic, k)
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong,
                   ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_void_p]
    fn(out, zero, 64, nonce, ctr, key)
    return list(struct.unpack("<16I", bytes(out)))


def check(ks):
    ok = True
    for vi, v in enumerate(VECTORS):
        k1 = bytes.fromhex(v["k1"]); n1 = bytes.fromhex(v["n1"]); c1 = v["c1"]
        k2 = bytes.fromhex(v["k2"]); n2 = bytes.fromhex(v["n2"]); c2 = v["c2"]
        a = ks(k1, n1, c1)
        b = ks(k2, n2, c2)
        got = [j for j in range(16) if b[j] == a[S2[j]]]
        exp1 = [int(x, 16) for x in v["ks1"]]
        exp2 = [int(x, 16) for x in v["ks2"]]
        rel_ok = all(j in got for j in PREDICTED)
        vec_ok = (a == exp1 and b == exp2)
        good = rel_ok and vec_ok
        ok = ok and good
        detail = ("relation holds on words {}".format(PREDICTED) if rel_ok
                  else "relation BROKEN (equal words: {})".format(got))
        vtag = "" if vec_ok else "  [keystream != frozen vector!]"
        print("  [{}] vector {}: {}{}".format("OK" if good else "FAIL",
                                              vi, detail, vtag))
    return ok


def main():
    print("Choro Phi2 related-key distinguisher - audit")
    print("relation: keystream2[j] == keystream1[S2[j]] for j in", PREDICTED)
    print("S2 =", S2)
    print()
    print("(a) reference choro.py:")
    ok = check(ks_reference)

    libpath = os.environ.get("LIBHARPIA")
    if libpath:
        print()
        print("(b) shipped binary {}:".format(libpath))
        try:
            import ctypes
            lib = ctypes.CDLL(libpath)
            ok = check(lambda k, n, c: ks_binary(lib, k, n, c)) and ok
        except Exception as e:
            print("  [SKIP] could not use libharpia.so: {}".format(e))
            print("  (arch mismatch or different symbol name; see ks_binary)")
    else:
        print()
        print("(b) shipped binary: set LIBHARPIA=/path/to/libharpia.so to include")

    print()
    print("RESULT:", "ALL CHECKS PASSED" if ok else "FAILURE - see above")
    sys.exit(0 if ok else 1)


# ---------------------------------------------------------------- NOTES
#
# Severity / scope (audit summary):
#  * Full-round, probability 1, predicts 128 keystream bits (words 10,11,14,15).
#  * RELATED-KEY: state 2's (key,nonce,counter) is a fixed nonlinear function of
#    state 1's; state 1's nonce even appears inside state 2's key. Standard
#    related-key models allow only simple (XOR/rotation) relations, so this is
#    certificational, not a single-key break.
#  * Does NOT reduce to single-key: no symmetry moves only nonce/counter words
#    (verified by search); a single-key version would need ~350 bits of key
#    conditions against 96 bits of attacker freedom.
#  * Partner-key condition is cheap from state 2's side: any key with
#    key-word 3 == 0x55555555 has ~2^32 valid nonce/counter partners, found in
#    closed form. From state 1's side ~2^160 of 2^256 keys have a partner.
#  * Phi1 (S^1) is blocked by the constants; Phi3 (S^3) predicts only one word.
#    Phi2 is the only usable member, and the diagonal-shift family is the
#    COMPLETE exact-symmetry group of the round function (verified by search).
#  * Exploitable only where an attacker can force keys into the relation, or
#    where the permutation is used unkeyed (hash/sponge). In libharpia's AEAD
#    and message paths, keys are pseudorandom with no such derivation.
#
if __name__ == "__main__":
    main()
