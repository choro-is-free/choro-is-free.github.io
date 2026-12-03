"""
choro_single_key_slides.py - search for single-key slid pairs in Choro-02.

Structure: P = R'^32 with half-round R' = S1 o A2 (A2 = first two quarter-rounds
of _ROUND, S1 = diagonal word shift by (1,1)). Two valid states s, s' with
s' = R'^j(s) satisfy P(s') = R'^j(P(s)) with probability 1. If they share the
SAME key words (different nonce/counter), one key's keystream contains slid
blocks: a single-key property, no related-key oracle needed.

Modes
  search  (default)  key-equal query for offsets j (the real question)
  control            same query WITHOUT key equality (related-key; expect
                     j=1 UNSAT, j=2,3 SAT) - run this first to trust results
  count              calibration: force only the first m key words equal,
                     predicted log2(#solutions) = 256 - 32*m

Examples
  python3 choro_single_key_slides.py control --bzla
  python3 choro_single_key_slides.py search --offsets 1-8 --bzla --jobs 8 --timeout 86400
  python3 choro_single_key_slides.py count --offsets 2 --m 0-8 --bzla --timeout 3600
  python3 choro_single_key_slides.py search --offsets 2-4 --dump smt/   # for bitwuzla/cvc5 CLI

Every SAT model is verified concretely (slide relation through the full
permutation, key equality, keystream via choro.py) before being reported.
Requires choro.py alongside; pip install z3-solver [bitwuzla].
"""
import argparse, os, re, struct, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import z3
import choro

M = 0xFFFFFFFF
QR = list(choro._ROUND)
CONST = choro.CONST
CSLOTS = (5, 6, 9, 10)
KEYSLOTS = (2, 3, 7, 11, 12, 13, 14, 15)
KEY_ORDER = (15, 11, 14, 2, 3, 7, 12, 13)        # order used by `count` mode
S1 = [4 * (((i // 4) + 1) % 4) + ((i % 4) + 1) % 4 for i in range(16)]
S2 = [4 * (((i // 4) + 2) % 4) + ((i % 4) + 2) % 4 for i in range(16)]


# ------------------------------------------------------------------ concrete
def half_round(x):
    y = list(x)
    for q in QR[:2]: choro._qr(y, *q)
    return [y[S1[i]] for i in range(16)]

def half_rounds(x, j):
    for _ in range(j): x = half_round(x)
    return x

def perm(s):
    x = list(s)
    for _ in range(choro.ROUNDS // 2):
        for q in QR: choro._qr(x, *q)
    return x

def state_to_inputs(s):
    k = [0] * 8
    k[7], k[0], k[1], k[2] = s[2], s[3], s[7], s[11]
    k[4], k[5], k[6], k[3] = s[12], s[13], s[14], s[15]
    key, nonce, ctr = struct.pack("<8I", *k), struct.pack("<2I", s[1], s[8]), s[0] | (s[4] << 32)
    assert choro._setup(key, nonce, ctr, False) == list(s)
    return key, nonce, ctr

def keystream(s):
    key, nonce, ctr = state_to_inputs(s)
    return list(struct.unpack("<16I", choro.stream_xor_ic(bytes(64), nonce, ctr, key)))


# ------------------------------------------------------------------ symbolic
def zrotl(v, n): return z3.Concat(z3.Extract(31 - n, 0, v), z3.Extract(31, 32 - n, v))

def zqr(x, a, b, c, d):
    x[a] = x[a] + x[b]; x[d] = zrotl(x[d] ^ x[a], 28)
    x[c] = x[c] + x[d]; x[b] = zrotl(x[b] ^ x[c], 15)
    x[a] = x[a] + x[b]; x[d] = zrotl(x[d] ^ x[a], 7)
    x[c] = x[c] + x[d]; x[b] = zrotl(x[b] ^ x[c], 8)

def zhalf_round(x):
    y = list(x)
    for q in QR[:2]: zqr(y, *q)
    return [y[S1[i]] for i in range(16)]

def build(j, key_words):
    """Valid s, valid s' = R'^j(s), s'[k] == s[k] for k in key_words, s' != s."""
    sol = z3.Solver()
    v = [z3.BitVec(f"s{i}", 32) for i in range(16)]
    w = list(v)
    for _ in range(j): w = zhalf_round(w)
    for sl, c in zip(CSLOTS, CONST): sol.add(v[sl] == c, w[sl] == c)
    for k in key_words: sol.add(w[k] == v[k])
    sol.add(z3.Or([w[i] != v[i] for i in range(16)]))
    return sol, v


# ------------------------------------------------------------------ solving
def run_query(j, key_words, use_bzla, timeout, dump=None, tag=""):
    sol, v = build(j, key_words)
    if dump:
        os.makedirs(dump, exist_ok=True)
        p = os.path.join(dump, f"slide_j{j}_{tag}.smt2")
        names = " ".join(f"s{i}" for i in range(16))
        with open(p, "w") as fh:
            fh.write(sol.to_smt2().replace("(check-sat)", f"(check-sat)\n(get-value ({names}))"))
        return "dumped", p, 0.0
    t0 = time.time()
    if not use_bzla:
        if timeout: sol.set("timeout", timeout * 1000)
        r = sol.check()
        st = str(r); model = None
        if r == z3.sat:
            m = sol.model(); model = [m.eval(x, model_completion=True).as_long() for x in v]
        return st, model, time.time() - t0
    names = " ".join(f"s{i}" for i in range(16))
    with tempfile.NamedTemporaryFile("w", suffix=".smt2", delete=False) as fh:
        fh.write(sol.to_smt2().replace("(check-sat)", f"(check-sat)\n(get-value ({names}))"))
        path = fh.name
    try:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "_bzla", path, str(timeout or 0)],
                           capture_output=True, text=True,
                           timeout=(timeout + 60) if timeout else None)
        out = p.stdout
    except subprocess.TimeoutExpired:
        out = "unknown"
    finally:
        os.unlink(path)
    st = out.split()[0] if out.strip() else "error"
    model = None
    if st == "sat":
        vals = {m.group(1): int(m.group(2), 2) for m in re.finditer(r"\((s\d+) #b([01]+)\)", out)}
        model = [vals.get(f"s{i}", 0) for i in range(16)]
    return st, model, time.time() - t0

def verify(j, s, key_words):
    """Concrete check of a SAT model. Returns a short report string."""
    s2 = half_rounds(s, j)
    ok_valid = all(s[sl] == c and s2[sl] == c for sl, c in zip(CSLOTS, CONST))
    ok_keys = all(s2[k] == s[k] for k in key_words)
    ok_slide = perm(s2) == half_rounds(perm(s), j)          # P(s') == R'^j(P(s))
    k1, n1, c1 = state_to_inputs(s); k2, n2, c2 = state_to_inputs(s2)
    ks1, ks2 = keystream(s), keystream(s2)
    vis = [i for i in range(16) if ks2[i] == ks1[S2[i]]] if j == 2 else []
    rep = (f"valid={ok_valid} keys_equal_as_required={ok_keys} slide_through_P={ok_slide}\n"
           f"      s : key={k1.hex()} nonce={n1.hex()} ctr={c1}\n"
           f"      s': key={k2.hex()} nonce={n2.hex()} ctr={c2}")
    if j == 2: rep += f"\n      keystream words with ks'[i]==ks[S2[i]]: {vis}"
    return ok_valid and ok_keys and ok_slide, rep


def bzla_worker(path, secs):
    import bitwuzla as bw
    tm = bw.TermManager(); o = bw.Options()
    o.set(bw.Option.PRODUCE_MODELS, True)
    if secs: o.set(bw.Option.TIME_LIMIT_PER, secs * 1000)
    bw.Parser(tm, o, "smt2").parse(path)


def _work(job, use_bzla, timeout, dump):
    j, kw, label, tag = job
    return job, run_query(j, kw, use_bzla, timeout, dump, tag)


def parse_range(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_bzla":
        return bzla_worker(sys.argv[2], int(sys.argv[3]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["search", "control", "count"])
    ap.add_argument("--offsets", default=None, help="e.g. 1-8 or 2,3,5 (half-rounds)")
    ap.add_argument("--m", default="0-8", help="count mode: numbers of key words forced equal")
    ap.add_argument("--bzla", action="store_true", help="use bitwuzla (much faster on ARX)")
    ap.add_argument("--timeout", type=int, default=600, help="seconds per query, 0 = none")
    ap.add_argument("--jobs", type=int, default=1, help="parallel queries")
    ap.add_argument("--dump", metavar="DIR", help="write SMT-LIB instead of solving")
    a = ap.parse_args()

    # sanity: the decomposition this whole search rests on
    import random
    t = [random.getrandbits(32) for _ in range(16)]
    assert half_rounds(t, 32) == perm(t), "P != R'^32 - choro.py differs from expected"
    zt = zhalf_round([z3.BitVecVal(x, 32) for x in t])
    assert [z3.simplify(x).as_long() for x in zt] == half_round(t), "symbolic half-round mismatch"
    print("sanity: P == R'^32 and symbolic half-round matches concrete", flush=True)

    jobs = []
    if a.mode == "search":
        for j in parse_range(a.offsets or "1-8"): jobs.append((j, KEYSLOTS, f"search j={j}", "search"))
    elif a.mode == "control":
        for j in parse_range(a.offsets or "1-3"): jobs.append((j, (), f"control j={j} (no key equality)", "control"))
    else:
        for j in parse_range(a.offsets or "2"):
            for m in parse_range(a.m):
                jobs.append((j, KEY_ORDER[:m], f"count j={j} m={m} (pred. 2^{256 - 32 * m})", f"m{m}"))

    # One PROCESS per query: z3's Python API shares a global context that is not
    # thread-safe, so formulas must never be built concurrently in one process.
    with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        futs = [ex.submit(_work, jb, a.bzla, a.timeout, a.dump) for jb in jobs]
        for fut in as_completed(futs):
            (j, kw, label, _), (st, model, dt) = fut.result()
            if st == "dumped":
                print(f"{label}: wrote {model}", flush=True); continue
            print(f"{label}: {st} ({dt:.1f}s)", flush=True)
            if st == "sat" and model:
                ok, rep = verify(j, model, kw)
                print(f"   verified={ok}\n      {rep}", flush=True)


if __name__ == "__main__":
    main()
