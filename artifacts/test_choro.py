"""Known-answer tests for choro.py, extracted from libharpia.so itself.

Each vector was produced by emulating the library's own core routine, so a
passing run means the Python port is byte-for-byte interoperable.

    python3 test_choro.py
"""

import choro

# (key_hex, nonce_hex, initial_counter, message_length, keystream_hex)
VECTORS = [
    ("0000000000000000000000000000000000000000000000000000000000000000",
     "0000000000000000", 0x0, 64,
     "b2b05f232dc5cf3e9c4dbdd4fc3aab12153aacd9ba32af8c71b9a4d20d8d578ef2f0871ee73cdabb4e8b27c94f9c13b629f7388b4e78625376d29fc6917177ec"),
    ("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
     "0001020304050607", 0x0, 128,
     "8d37573f1b842d374771fe79b9d3f021fb1902b780c5f99da2aa1ad92fccc8432b3a44eabb8f25e2f0ee0dff2998a355998e04647d2d9a7cb68679e4001c74b786037a50ecac8e42690127258b7901573f10ebe2edba90cd7829a11bebbe510ec6e3a25ed6dc16cabace6e6f73925e7c301dd70b19efd57ca14ab5b06af4aa99"),
    ("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
     "0001020304050607", 0x1, 64,
     "86037a50ecac8e42690127258b7901573f10ebe2edba90cd7829a11bebbe510ec6e3a25ed6dc16cabace6e6f73925e7c301dd70b19efd57ca14ab5b06af4aa99"),
    ("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
     "0000000000000000", 0xffffffff, 128,
     "344992baf38a5c4f3f34b71445d69f48d18f73933fc71bfa9ac1b2c47ba1095f4d31bb97b16ad97513f67a980fb9a4248ce57c05a06c32ac36661c97407378a4a02ae80aff285852c25def23bf7acc10c851dd3b5b7a90f06e7aef28e484d2122519dc191a429170d2f83805b204212450b87a81d181cb9fbe5aae403ec981da"),
    ("8f3b1c5a7d2e4906b1c8d05f3a7e2941cc5d8b0a6f1e3d72905ab4c6178e2f30",
     "0123456789abcdef", 0x123456789, 70,
     "bf915f3e5b181e41928558af1a33fd32fc1d9f7d6451aa8a080b335a921a2b6b7d2ed609081a72e629bd2522c7f7b716d511d6244fce04f4008069a44f2f1bfd3a543d273b6b"),
]

IETF_VECTORS = [
    ("0000000000000000000000000000000000000000000000000000000000000000",
     "000000000000000000000000", 0x0, 64,
     "b2b05f232dc5cf3e9c4dbdd4fc3aab12153aacd9ba32af8c71b9a4d20d8d578ef2f0871ee73cdabb4e8b27c94f9c13b629f7388b4e78625376d29fc6917177ec"),
    ("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
     "000102030405060708090a0b", 0x0, 128,
     "5da5b0f6e8381bce9c614351cdf42d87c47f8331781681e344d46c78d3da4d73b75e2d715bb72393cb6f74430a42528598849450a86497ce102a3d5c66102d7d347663064a7cfd625ad4342996bd50fef58c1707ce2ec01a1628c164670de24815536e57f0aecff4fa693c8cf2479f6b854d3d1ac3c5943ae72912cc96e6c171"),
    ("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
     "000102030405060708090a0b", 0x7, 65,
     "4ce04869fa91be29b1d02f723a9922464173a1a2bdc341732de9ee57d196bda2cd4b03d83704dd4ec3f58195ee947869b1277ac73879b8ffb5199a0360d6657af5"),
    ("a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5",
     "000000090000004a00000000", 0x1, 114,
     "af339385dd5d9cde501dc34026f1c87d9da0723de1d64abd539f9486981878708727a1821b6c3f03bf04225d5b1e5fa1d049185ef7ed68655589714af76aa7def0517bc96de50376ecedd8aadcd06c5674f4526e387e3fa1314bc94ce3acf8137435a1cfbfec6b4494353da42c730901dd7b"),
]


def main():
    ok = 0
    for kh, nh, ic, ln, want in VECTORS:
        got = choro.stream_xor_ic(bytes(ln), bytes.fromhex(nh), ic,
                                  bytes.fromhex(kh)).hex()
        assert got == want, "choro02 mismatch:\n  got  %s\n  want %s" % (got, want)
        ok += 1
    for kh, nh, ic, ln, want in IETF_VECTORS:
        got = choro.ietf_stream_xor_ic(bytes(ln), bytes.fromhex(nh), ic,
                                       bytes.fromhex(kh)).hex()
        assert got == want, "choro02-ietf mismatch:\n  got  %s\n  want %s" % (got, want)
        ok += 1

    # stream() must equal xor_ic() with counter 0 against a zero message
    key, nonce = bytes(range(32)), bytes(range(8))
    assert choro.stream(256, nonce, key) == choro.stream_xor_ic(
        bytes(256), nonce, 0, key)
    ok += 1

    # XOR is an involution, and partial blocks line up with full ones
    msg = bytes(range(256)) * 3
    ct = choro.stream_xor(msg, nonce, key)
    assert choro.stream_xor(ct, nonce, key) == msg
    full = choro.stream(len(msg), nonce, key)
    for cut in (1, 63, 64, 65, 191, 192):
        assert choro.stream(cut, nonce, key) == full[:cut]
    ok += 1

    print("%d/%d checks passed" % (ok, ok))


if __name__ == "__main__":
    main()
