"""Known-answer tests for harpia_aead.py, taken from libharpia.so itself.

    python3 test_harpia_aead.py
"""

import harpia_aead as aead

# (key_hex, nonce_hex, plaintext_hex, sealed_hex)
VECTORS = [
    ("0000000000000000000000000000000000000000000000000000000000000000",
     "000000000000000000000000",
     "",
     "00000000000000000000000000000000000000002df829749ea31001add585b66b434b70"),
    ("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
     "000000090000004a00000000",
     "4c616469657320616e642047656e746c656d656e206f662074686520636c617373206f66203939",
     "000000090000004a00000000a138163d4260a487cebee95abd1297285a93589b8620089ad1e97701a1a7fc717e3129acc23e0e2700000000000000b12299c12bc43e79bd90c726de152f55"),
    ("a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5",
     "0102030405060708090a0b0c",
     "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f",
     "0102030405060708090a0b0cbe58892719c92aeb1a1aef1ce20d182aee071d8a32568c4bfdf33793a20f6910b3995914a3ef65a61bc5110bcf9b9116c230fdff3b9e156684eebefba93da06840000000000000005aaa18eadd06324e7211e5eea1964dce"),
    ("8f3b1c5a7d2e4906b1c8d05f3a7e2941cc5d8b0a6f1e3d72905ab4c6178e2f30",
     "ffffffffffffffffffffffff",
     "7878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878787878",
     "fffffffffffffffffffffffff9eaa843399dadf167df7077baf3875e3e30c242661837f3d4a249d0a4dea922f8cbf31ec53195ba6ca039b120fcd435d037674c99a4dc6fb1467cd2da317f1ec738cac49922b537b960d36af09d28787ca146879e2ec7d405fbe0ad069f2d8cb0595283da26bdcf522d166e2c7c5786b5075417fcf6c1ee320450fa953b01a744195ee851081241bd876d68f47dc65a425cdc45411900178ae68c28e72048ee218d63083895fda129592935cf84acc7b66043ca94a04d4f4ebf610d4adb5b8198cb64bdb7cba108c8000000000000000cbf9de106fe5a18bde46f01bfc4ee50"),
]


def main():
    ok = 0
    for kh, nh, ph, sh in VECTORS:
        key, nonce, pt = bytes.fromhex(kh), bytes.fromhex(nh), bytes.fromhex(ph)
        got = aead.seal(pt, key, nonce=nonce)
        assert got.hex() == sh, "seal mismatch:\n  got  %s\n  want %s" % (got.hex(), sh)
        assert aead.open(bytes.fromhex(sh), key) == pt, "open mismatch"
        ok += 2

    # random nonce path still round-trips
    key = bytes(range(32))
    msg = b"the quick brown fox" * 9
    assert aead.open(aead.seal(msg, key), key) == msg
    ok += 1

    # every single-bit flip must be rejected, in each field
    sealed = bytearray(aead.seal(b"tamper me", key))
    for pos in (0, 11, 12, 20, len(sealed) - 20, len(sealed) - 17, len(sealed) - 1):
        bad = bytearray(sealed)
        bad[pos] ^= 1
        try:
            aead.open(bytes(bad), key)
        except aead.AuthenticationError:
            ok += 1
        else:
            raise AssertionError("tampering at offset %d was accepted" % pos)

    # truncation must be rejected, not misparsed
    for cut in (0, 1, aead.OVERHEAD - 1, aead.OVERHEAD + 3):
        try:
            aead.open(bytes(sealed[:cut]), key)
        except aead.AuthenticationError:
            ok += 1
        else:
            raise AssertionError("truncation to %d bytes was accepted" % cut)

    print("%d/%d checks passed" % (ok, ok))


if __name__ == "__main__":
    main()
