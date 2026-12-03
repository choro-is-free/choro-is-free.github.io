"""
choro_slide_evidence.py - reproducible evidence for the Choro-02 slide result
and its limits.

CLAIM. The 64-quarter-round permutation is P = R^16 with R = S o A4 (A4 = first
four quarter-rounds of _ROUND, S = diagonal word shift by (2,2)). Rounds are
identical and constant-free, so P commutes with R. A valid slid pair
s2 = R^-1(s1) therefore determines the key: from the two 64-byte keystream
blocks and s1's public nonce/counter, the full 256-bit key is recovered.

LIMITS. This is NOT a related-key attack in any standard model:
  - the partner's key, nonce and counter are a nonlinear function of the
    secret key (not an XOR/rotation relation the attacker can specify);
  - whether s1 has a valid partner at all depends on the secret key, so the
    attacker cannot choose s1's nonce/counter blindly.

Sections
  E1  structure: P == R^16, Phi2 == R^-1, P commutes with R
  E2  valid slid pairs exist; slide holds through P; 128 visible keystream bits
  E3  key recovery from one slid pair (attacker sees ks1, ks2, s1's nonce/ctr)
  E4  same, on the audit's frozen vectors (validated against libharpia.so)
  L1  the relation is key-dependent and nonlinear (not a key difference)
  L2  partner existence depends on the secret key; blind attempts fail

    python3 choro_slide_evidence.py            # bitwuzla if installed, else z3
    python3 choro_slide_evidence.py --pairs 10 --blind 200000

Requires choro.py alongside; audit_phi2.py alongside enables E4.
pip install z3-solver [bitwuzla]
"""
import argparse, os, random, re, struct, subprocess, sys, tempfile, time
import z3
import choro

M = 0xFFFFFFFF
QR = list(choro._ROUND)
CONST = choro.CONST
CSLOTS = (5, 6, 9, 10)
KEYSLOTS = (2, 3, 7, 11, 12, 13, 14, 15)
S = [4 * (((i // 4) + 2) % 4) + ((i % 4) + 2) % 4 for i in range(16)]   # involution

try:
    import bitwuzla  # noqa: F401
    HAVE_BZLA = True
except ImportError:
    HAVE_BZLA = False


# ================================================================ concrete
def rotr(v, n): return ((v >> n) | (v << (32 - n))) & M

def qr_inv(x, a, b, c, d):
    x[b] = rotr(x[b], 8) ^ x[c];  x[c] = (x[c] - x[d]) & M
    x[d] = rotr(x[d], 7) ^ x[a];  x[a] = (x[a] - x[b]) & M
    x[b] = rotr(x[b], 15) ^ x[c]; x[c] = (x[c] - x[d]) & M
    x[d] = rotr(x[d], 28) ^ x[a]; x[a] = (x[a] - x[b]) & M

def A4(x):
    y = list(x)
    for q in QR[:4]: choro._qr(y, *q)
    return y

def A4_inv(x):
    y = list(x)
    for q in reversed(QR[:4]): qr_inv(y, *q)
    return y

def R(x):      return [A4(x)[S[i]] for i in range(16)]           # S o A4
def R_inv(x):  return A4_inv([x[S[i]] for i in range(16)])       # A4^-1 o S

def perm(s):
    x = list(s)
    for _ in range(choro.ROUNDS // 2):
        for q in QR: choro._qr(x, *q)
    return x

def valid(s): return all(s[sl] == c for sl, c in zip(CSLOTS, CONST))

def state_to_inputs(s):
    k = [0] * 8
    k[7], k[0], k[1], k[2] = s[2], s[3], s[7], s[11]
    k[4], k[5], k[6], k[3] = s[12], s[13], s[14], s[15]
    key, nonce, ctr = struct.pack("<8I", *k), struct.pack("<2I", s[1], s[8]), s[0] | (s[4] << 32)
    assert choro._setup(key, nonce, ctr, False) == list(s)
    return key, nonce, ctr

def keystream(s):
    """64-byte block via the reference API (not via perm), as 16 LE words."""
    key, nonce, ctr = state_to_inputs(s)
    return list(struct.unpack("<16I", choro.stream_xor_ic(bytes(64), nonce, ctr, key)))


# ================================================================ symbolic
def zrotl(v, n): return z3.Concat(z3.Extract(31 - n, 0, v), z3.Extract(31, 32 - n, v))

def zqr(x, a, b, c, d):
    x[a] = x[a] + x[b]; x[d] = zrotl(x[d] ^ x[a], 28)
    x[c] = x[c] + x[d]; x[b] = zrotl(x[b] ^ x[c], 15)
    x[a] = x[a] + x[b]; x[d] = zrotl(x[d] ^ x[a], 7)
    x[c] = x[c] + x[d]; x[b] = zrotl(x[b] ^ x[c], 8)

def zA4(x):
    y = list(x)
    for q in QR[:4]: zqr(y, *q)
    return y


def solve(sol, out_vars, timeout):
    """Return ('sat', {name: value}) / (status, None). Bitwuzla if available."""
    if not HAVE_BZLA:
        sol.set("timeout", timeout * 1000)
        r = sol.check()
        if r != z3.sat: return str(r), None
        m = sol.model()
        return "sat", {str(v): m.eval(v, model_completion=True).as_long() for v in out_vars}
    smt = sol.to_smt2()
    # z3 only declares symbols that occur in a constraint; ask only for those.
    # Callers treat a missing name as unconstrained (any value satisfies).
    declared = set(re.findall(r"\(declare-fun (\S+) \(\)", smt))
    names = " ".join(str(v) for v in out_vars if str(v) in declared)
    if names:
        smt = smt.replace("(check-sat)", f"(check-sat)\n(get-value ({names}))")
    with tempfile.NamedTemporaryFile("w", suffix=".smt2", delete=False) as fh:
        fh.write(smt)
        path = fh.name
    try:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "_bzla", path, str(timeout)],
                           capture_output=True, text=True, timeout=timeout + 60)
        out = p.stdout
    except subprocess.TimeoutExpired:
        out = "unknown"
    finally:
        os.unlink(path)
    st = out.split()[0] if out.strip() else "error"
    if st != "sat": return st, None
    return "sat", {m.group(1): int(m.group(2), 2) for m in re.finditer(r"\((\w+) #b([01]+)\)", out)}


# ================================================================ pairs
def make_pair(seed, timeout=120):
    """Random valid slid pair, built WITH full knowledge (from s2's side)."""
    rnd = random.Random(seed)
    sol = z3.Solver()
    v = [z3.BitVec(f"v{i}", 32) for i in range(16)]
    for sl, c in zip(CSLOTS, CONST): sol.add(v[sl] == c)          # s2 valid
    t = zA4(v)
    for sl, c in zip(CSLOTS, CONST): sol.add(t[S[sl]] == c)        # s1 = S(A4(s2)) valid
    for w in (2, 3, 7, 12, 13):                                    # diversify
        sol.add(z3.Extract(15, 0, v[w]) == rnd.getrandbits(16))
    st, vals = solve(sol, v, timeout)
    assert st == "sat", f"pair generation: {st}"
    s2 = [vals.get(f"v{i}", rnd.getrandbits(32)) for i in range(16)]   # free words: random
    s1 = R(s2)
    assert valid(s1) and valid(s2)
    return s1, s2


# ================================================================ attack
def recover_keys(ks1, ks2, s1_public, timeout=300, cap=64):
    """Enumerate all solutions of the slide system; keep those regenerating ks1.

    Unknowns: s1's 8 key words; s2 entirely (only its constants are known).
        A4(s2)       = S(s1)
        A4(ks2 - s2) = S(ks1 - s1)
    """
    sol = z3.Solver()
    a = [z3.BitVec(f"a{i}", 32) if i in KEYSLOTS else z3.BitVecVal(s1_public[i], 32) for i in range(16)]
    b = [z3.BitVec(f"b{i}", 32) for i in range(16)]
    for sl, c in zip(CSLOTS, CONST): sol.add(b[sl] == c)
    x = zA4(b)
    for i in range(16): sol.add(x[i] == a[S[i]])
    y = zA4([z3.BitVecVal(ks2[i], 32) - b[i] for i in range(16)])
    for i in range(16): sol.add(y[i] == z3.BitVecVal(ks1[S[i]], 32) - a[S[i]])
    keyvars = [a[i] for i in KEYSLOTS]
    found, cands = [], 0
    while cands < cap:
        st, vals = solve(sol, keyvars, timeout)
        if st != "sat": return found, cands, st
        cands += 1
        if any(f"a{i}" not in vals for i in KEYSLOTS):
            return found, cands, "underdetermined key word"     # never observed
        k = {i: vals[f"a{i}"] for i in KEYSLOTS}
        trial = [k.get(i, s1_public[i]) for i in range(16)]
        if keystream(trial) == ks1: found.append(trial)
        sol.add(z3.Or([a[i] != k[i] for i in KEYSLOTS]))
    return found, cands, "cap"


# ================================================================ sections
def E1(n=8):
    print("E1  structure")
    ts = [[random.getrandbits(32) for _ in range(16)] for _ in range(n)]
    def iterR(x):
        for _ in range(16): x = R(x)
        return x
    print(f"    P == R^16 on {n} random states:            {all(perm(t) == iterR(t) for t in ts)}")
    print(f"    P o R == R o P:                            {all(perm(R(t)) == R(perm(t)) for t in ts)}")
    print(f"    R_inv o R == id (Phi2 = A4^-1 o S2 = R^-1): {all(R_inv(R(t)) == t for t in ts)}")

def E2_E3(pairs, timeout):
    print(f"E2  valid slid pairs (built with knowledge of both states)")
    print(f"E3  key recovery: attacker sees ks1, ks2 and s1's nonce/counter only")
    ok_all = 0
    for p in range(pairs):
        s1, s2 = make_pair(p)
        ks1, ks2 = keystream(s1), keystream(s2)
        slide = perm(s1) == R(perm(s2))
        vis = [j for j in range(16) if ks2[j] == ks1[S[j]]]
        lin = (s1[0] == CONST[3], s2[15] == CONST[0], s2[11] == s1[1], s2[14] == s1[4])
        public = [0 if i in KEYSLOTS else s1[i] for i in range(16)]
        t0 = time.time()
        found, cands, end = recover_keys(ks1, ks2, public, timeout)
        dt = time.time() - t0
        hit = len(found) == 1 and all(found[0][i] == s1[i] for i in KEYSLOTS)
        ok_all += hit
        print(f"    pair {p}: slide through P={slide}  visible words={vis}  linear conds={all(lin)}  "
              f"| {cands} cand(s), end={end}, unique true key={hit}  ({dt:.1f}s)")
    print(f"    => unique correct key recovered for {ok_all}/{pairs} pairs")

def E4(timeout):
    try:
        from audit_phi2 import VECTORS
    except ImportError:
        print("E4  skipped (audit_phi2.py not found)"); return
    print("E4  key recovery on the audit's frozen vectors (validated against libharpia.so)")
    for vi, v in enumerate(VECTORS):
        s1 = choro._setup(bytes.fromhex(v["k1"]), bytes.fromhex(v["n1"]), v["c1"], False)
        ks1 = [int(x, 16) for x in v["ks1"]]; ks2 = [int(x, 16) for x in v["ks2"]]
        public = [0 if i in KEYSLOTS else s1[i] for i in range(16)]
        t0 = time.time()
        found, cands, end = recover_keys(ks1, ks2, public, timeout)
        keys = [state_to_inputs(f)[0].hex() for f in found]
        print(f"    vector {vi}: {cands} cand(s), recovered k1 == audit k1: {keys == [v['k1']]}  "
              f"({time.time() - t0:.1f}s)")

def L1(pairs):
    print("L1  the relation is a key-dependent nonlinear map, not a key difference")
    diffs = set()
    for p in range(pairs):
        s1, s2 = make_pair(100 + p)
        k1, _, _ = state_to_inputs(s1); k2, _, _ = state_to_inputs(s2)
        diffs.add(bytes(x ^ y for x, y in zip(k1, k2)).hex())
    print(f"    distinct key1 XOR key2 values over {pairs} pairs: {len(diffs)}  "
          f"(a fixed XOR relation would give 1)")
    s1, s2 = make_pair(200)
    t = list(s1); t[12] ^= 1                       # flip one key bit of s1
    u = R_inv(t)
    changed = sum(u[i] != s2[i] for i in range(16))
    print(f"    flip 1 key bit of s1 -> partner state words changed: {changed}/16; "
          f"partner still valid: {valid(u)}")

def L2(pairs, blind):
    print("L2  partner existence depends on the secret key")
    keep = tot = 0
    for p in range(pairs):
        s1, _ = make_pair(300 + p)
        assert valid(R_inv(s1))
        for w in KEYSLOTS:
            for bit in (0, 13, 31):
                t = list(s1); t[w] ^= 1 << bit; tot += 1
                keep += valid(R_inv(t))
    print(f"    same nonce/counter, one key bit flipped: partner still valid in {keep}/{tot}")
    rnd = random.Random(1); hits = 0
    for _ in range(blind):
        s = [rnd.getrandbits(32) for _ in range(16)]
        for sl, c in zip(CSLOTS, CONST): s[sl] = c
        s[0] = CONST[3]                            # attacker already pins counter-lo
        hits += valid(R_inv(s))
    print(f"    random key, attacker-chosen random nonce/ctr-hi (ctr-lo pinned): "
          f"{hits}/{blind} have a valid partner (heuristic rate ~2^-96)")


def bzla_worker(path, secs):
    import bitwuzla as bw
    tm = bw.TermManager(); o = bw.Options()
    o.set(bw.Option.PRODUCE_MODELS, True)
    if secs: o.set(bw.Option.TIME_LIMIT_PER, secs * 1000)
    bw.Parser(tm, o, "smt2").parse(path)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_bzla":
        return bzla_worker(sys.argv[2], int(sys.argv[3]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--blind", type=int, default=100000)
    ap.add_argument("--timeout", type=int, default=300)
    a = ap.parse_args()
    print(f"solver: {'bitwuzla' if HAVE_BZLA else 'z3 (slow; pip install bitwuzla)'}\n")
    E1(); print()
    E2_E3(a.pairs, a.timeout); print()
    E4(a.timeout); print()
    L1(a.pairs); print()
    L2(a.pairs, a.blind)


if __name__ == "__main__":
    main()
