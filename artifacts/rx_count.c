/*
 * rx_count.c - fast rotational / rotational-XOR (RX) bias counter for the
 * Choro-02 permutation, with ChaCha as a baseline.  C port of rx_harness.py /
 * rx_batched.py with identical pair construction and statistics.
 *
 * Pairs: X' = rotl(X, g) on every word; in --mode rx the constant words are
 * reset to the (unrotated) constants in both X and X'.  After each of the
 * first --max-qr quarter-rounds it counts, for every one of the 512 bits,
 * how often D = rotl(P(X), g) ^ P(X') has that bit set, and reports the
 * largest bias |Pr[bit=1] - 1/2|.
 *
 * Build:
 *   gcc -O3 -march=native -fopenmp rx_count.c -o rx_count -lm
 *   (without -fopenmp it still builds and runs single-threaded)
 *
 * Run:
 *   ./rx_count --selftest
 *   OMP_NUM_THREADS=8 ./rx_count --cipher choro --mode rx --gamma 2 \
 *       --logn 30 --max-qr 16 --out choro_rx_g2.npy
 *
 * Results are deterministic for a given --seed regardless of thread count
 * (each 2^16-sample block has its own RNG stream).  --out writes the raw
 * counts as an int64 .npy of shape (max_qr, 16, 32), same layout as
 * rx_batched.py, so np.load() works directly.
 */
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAXQR   80
#define BLOCK   (1u << 16)       /* samples per block / RNG stream */

typedef struct {
    const char *name;
    int rot[4];
    int seq[8][4];
    int cslot[4];
    uint32_t c[4];
} cipher_t;

static const cipher_t CHORO = {
    "choro", {28, 15, 7, 8},
    {{0,1,2,3},{0,4,8,12},{5,6,7,4},{5,9,13,1},
     {10,11,8,9},{10,14,2,6},{15,12,13,14},{15,3,7,11}},
    {5, 6, 9, 10},
    {0x55555555u, 0xA5555555u, 0xA9555555u, 0x2AAD5555u},
};

static const cipher_t CHACHA = {
    "chacha", {16, 12, 8, 7},
    {{0,4,8,12},{1,5,9,13},{2,6,10,14},{3,7,11,15},
     {0,5,10,15},{1,6,11,12},{2,7,8,13},{3,4,9,14}},
    {0, 1, 2, 3},
    {0x61707865u, 0x3320646Eu, 0x79622D32u, 0x6B206574u},
};

static inline uint32_t rotl32(uint32_t v, int n)
{
    n &= 31;
    return n ? (v << n) | (v >> (32 - n)) : v;
}

static inline void qr(uint32_t *x, const int *q, const int *r)
{
    int a = q[0], b = q[1], c = q[2], d = q[3];
    x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], r[0]);
    x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], r[1]);
    x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], r[2]);
    x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], r[3]);
}

/* ------------------------------------------------------------- RNG */

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

typedef struct { uint64_t s[4]; } xoshiro_t;

static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t xnext(xoshiro_t *r)
{
    uint64_t *s = r->s, res = rotl64(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl64(s[3], 45);
    return res;
}

static void xseed(xoshiro_t *r, uint64_t seed, uint64_t stream)
{
    uint64_t sm = seed ^ (stream * 0xD1B54A32D192ED03ull);
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&sm);
}

/* ------------------------------------------------------- self-test */

static int selftest_one(const cipher_t *c, const uint32_t in[16], int nqr,
                        const char *want_hex)
{
    uint32_t x[16];
    unsigned char out[64];
    char hex[129];
    memcpy(x, in, sizeof x);
    for (int i = 0; i < nqr; i++) qr(x, c->seq[i % 8], c->rot);
    for (int i = 0; i < 16; i++) {
        uint32_t v = x[i] + in[i];
        for (int j = 0; j < 4; j++) out[4 * i + j] = (unsigned char)(v >> (8 * j));
    }
    for (int i = 0; i < 64; i++) sprintf(hex + 2 * i, "%02x", out[i]);
    int ok = strcmp(hex, want_hex) == 0;
    printf("selftest %-6s %s\n", c->name, ok ? "OK" : "FAIL");
    if (!ok) printf("  got  %s\n  want %s\n", hex, want_hex);
    return ok;
}

static int selftest(void)
{
    /* Choro-02, zero key / nonce / counter (test_choro.py vector 1). */
    uint32_t s1[16] = {0};
    for (int i = 0; i < 4; i++) s1[CHORO.cslot[i]] = CHORO.c[i];
    int ok = selftest_one(&CHORO, s1, 64,
        "b2b05f232dc5cf3e9c4dbdd4fc3aab12153aacd9ba32af8c71b9a4d20d8d578e"
        "f2f0871ee73cdabb4e8b27c94f9c13b629f7388b4e78625376d29fc6917177ec");

    /* ChaCha20 (RFC 8439 2.3.2): key 00..1f, counter 1,
       nonce 000000090000004a00000000. */
    uint32_t s2[16] = {0x61707865u, 0x3320646Eu, 0x79622D32u, 0x6B206574u};
    for (int i = 0; i < 8; i++)
        s2[4 + i] = (uint32_t)(4*i) | (uint32_t)(4*i+1) << 8 |
                    (uint32_t)(4*i+2) << 16 | (uint32_t)(4*i+3) << 24;
    s2[12] = 1; s2[13] = 0x09000000u; s2[14] = 0x4a000000u; s2[15] = 0;
    ok &= selftest_one(&CHACHA, s2, 80,
        "10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e"
        "d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e");
    return ok;
}

/* ------------------------------------------------------------ npy out */

static int write_npy(const char *path, const int64_t *data, int maxqr)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return 0; }
    char hdr[128];
    int n = snprintf(hdr, sizeof hdr,
        "{'descr': '<i8', 'fortran_order': False, 'shape': (%d, 16, 32), }",
        maxqr);
    int total = 10 + n + 1;
    int pad = (64 - total % 64) % 64;
    uint16_t hlen = (uint16_t)(n + pad + 1);
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    unsigned char hl[2] = {(unsigned char)(hlen & 0xff), (unsigned char)(hlen >> 8)};
    fwrite(hl, 1, 2, f);
    fwrite(hdr, 1, n, f);
    for (int i = 0; i < pad; i++) fputc(' ', f);
    fputc('\n', f);
    /* assumes a little-endian host (x86-64, aarch64) */
    fwrite(data, sizeof(int64_t), (size_t)maxqr * 16 * 32, f);
    fclose(f);
    return 1;
}

/* ---------------------------------------------------------------- main */

static void usage(void)
{
    fprintf(stderr,
        "usage: rx_count [--cipher choro|chacha] [--mode rx|pure] [--gamma G]\n"
        "                [--logn N] [--max-qr Q] [--seed S] [--out file.npy]\n"
        "       rx_count --selftest\n");
    exit(2);
}

int main(int argc, char **argv)
{
    const cipher_t *c = &CHORO;
    int rx = 1, g = 2, logn = 24, maxqr = 16;
    uint64_t seed = 1;
    const char *out = NULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--selftest")) return selftest() ? 0 : 1;
        if (i + 1 >= argc) usage();
        const char *v = argv[++i];
        if (!strcmp(a, "--cipher")) {
            if (!strcmp(v, "choro")) c = &CHORO;
            else if (!strcmp(v, "chacha")) c = &CHACHA;
            else usage();
        } else if (!strcmp(a, "--mode")) {
            if (!strcmp(v, "rx")) rx = 1;
            else if (!strcmp(v, "pure")) rx = 0;
            else usage();
        } else if (!strcmp(a, "--gamma")) g = atoi(v);
        else if (!strcmp(a, "--logn")) logn = atoi(v);
        else if (!strcmp(a, "--max-qr")) maxqr = atoi(v);
        else if (!strcmp(a, "--seed")) seed = strtoull(v, NULL, 0);
        else if (!strcmp(a, "--out")) out = v;
        else usage();
    }
    if (g < 1 || g > 31 || logn < 16 || logn > 50 || maxqr < 1 || maxqr > MAXQR)
        usage();
    if (!selftest()) { fprintf(stderr, "self-test failed, aborting\n"); return 1; }

    const uint64_t nblocks = 1ull << (logn - 16);
    const size_t ncount = (size_t)maxqr * 16 * 32;
    int64_t *total = calloc(ncount, sizeof *total);
    uint64_t done = 0;
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
    double t0 = omp_get_wtime();
#endif
    printf("%s %s gamma=%d  samples 2^%d  max-qr %d  threads %d\n",
           c->name, rx ? "rx" : "pure", g, logn, maxqr, nthreads);
    fflush(stdout);

#pragma omp parallel
    {
        /* Level 1: 4-deep bit-sliced counters, updated branchlessly each
           sample and laid out [q][plane][word] so the word loop vectorizes.
           Level 2: plain uint32 counts per (q, word, bit), refreshed every
           15 samples.  Level 3: per-thread int64 totals, once per block. */
        uint32_t (*l1)[4][16] = calloc(maxqr, sizeof *l1);
        uint32_t (*l2)[16][32] = calloc(maxqr, sizeof *l2);
        int64_t *local = calloc(ncount, sizeof *local);

#pragma omp for schedule(dynamic, 4)
        for (uint64_t blk = 0; blk < nblocks; blk++) {
            xoshiro_t r;
            xseed(&r, seed, blk);
            memset(l2, 0, (size_t)maxqr * sizeof *l2);
            int pending = 0;

            for (uint32_t s = 0; s < BLOCK; s++) {
                uint32_t x[16], y[16];
                for (int i = 0; i < 8; i++) {
                    uint64_t v = xnext(&r);
                    x[2 * i] = (uint32_t)v;
                    x[2 * i + 1] = (uint32_t)(v >> 32);
                }
                if (rx) for (int i = 0; i < 4; i++) x[c->cslot[i]] = c->c[i];
                for (int i = 0; i < 16; i++) y[i] = rotl32(x[i], g);
                if (rx) for (int i = 0; i < 4; i++) y[c->cslot[i]] = c->c[i];

                for (int q = 0; q < maxqr; q++) {
                    const int *sq = c->seq[q & 7];
                    qr(x, sq, c->rot);
                    qr(y, sq, c->rot);
                    uint32_t *p0 = l1[q][0], *p1 = l1[q][1],
                             *p2 = l1[q][2], *p3 = l1[q][3];
                    for (int w = 0; w < 16; w++) {
                        uint32_t cy = ((x[w] << g) | (x[w] >> (32 - g))) ^ y[w], t;
                        t = p0[w] & cy; p0[w] ^= cy; cy = t;
                        t = p1[w] & cy; p1[w] ^= cy; cy = t;
                        t = p2[w] & cy; p2[w] ^= cy; cy = t;
                        p3[w] ^= cy;               /* <= 15 samples: no overflow */
                    }
                }

                if (++pending == 15 || s == BLOCK - 1) {
                    for (int q = 0; q < maxqr; q++) {
                        for (int w = 0; w < 16; w++) {
                            uint32_t a0 = l1[q][0][w], a1 = l1[q][1][w],
                                     a2 = l1[q][2][w], a3 = l1[q][3][w];
                            uint32_t *dst = l2[q][w];
                            for (int b = 0; b < 32; b++)
                                dst[b] += ((a0 >> b) & 1) | (((a1 >> b) & 1) << 1) |
                                          (((a2 >> b) & 1) << 2) | (((a3 >> b) & 1) << 3);
                        }
                    }
                    memset(l1, 0, (size_t)maxqr * sizeof *l1);
                    pending = 0;
                }
            }
            for (int q = 0; q < maxqr; q++)
                for (int w = 0; w < 16; w++)
                    for (int b = 0; b < 32; b++)
                        local[((size_t)q * 16 + w) * 32 + b] += l2[q][w][b];

            uint64_t d;
#pragma omp atomic capture
            d = ++done;
            uint64_t step = nblocks >= 20 ? nblocks / 20 : 1;
            if (d % step == 0 || d == nblocks) {
#ifdef _OPENMP
                double el = omp_get_wtime() - t0;
                printf("block %" PRIu64 "/%" PRIu64 "  elapsed %.0fs  eta %.0fs\n",
                       d, nblocks, el, el / d * (nblocks - d));
#else
                printf("block %" PRIu64 "/%" PRIu64 "\n", d, nblocks);
#endif
                fflush(stdout);
            }
        }
#pragma omp critical
        for (size_t i = 0; i < ncount; i++) total[i] += local[i];
        free(local);
        free(l2);
        free(l1);
    }

    if (out && !write_npy(out, total, maxqr)) return 1;

    double n = ldexp(1.0, logn);
    double thresh = 5 * 0.5 / sqrt(n);
    printf("\nthreshold (5 sigma) 2^%.2f\n", log2(thresh));
    for (int q = 0; q < maxqr; q++) {
        double best = -1; int bw = 0, bb = 0;
        for (int w = 0; w < 16; w++)
            for (int b = 0; b < 32; b++) {
                double bias = fabs((double)total[((size_t)q * 16 + w) * 32 + b] / n - 0.5);
                if (bias > best) { best = bias; bw = w; bb = b; }
            }
        printf("QR %2d  max bias 2^%7.2f  at word %2d bit %2d  %s\n", q + 1,
               log2(best > 0 ? best : 1e-300), bw, bb,
               best > thresh ? "SIGNIFICANT" : "");
    }
    free(total);
    return 0;
}
