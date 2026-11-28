import pytest
from cryptography.exceptions import InvalidTag

from biometric_sim import create_biometric_template, rescan_biometric
from config import NONCE_LEN
from crypto_utils import (
    FE_T,
    ECCurveSim,
    Gen_BIO,
    Rep_BIO,
    asym_DEC,
    asym_ENC,
    generate_random_nonce,
    h,
    h_mask,
    mask,
    sym_DEC,
    sym_ENC,
    xor_bytes,
)


def test_hash_is_length_prefixed():
    assert h("ab", "c") != h("a", "bc")
    assert h(b"x") == h("x")
    assert len(h("anything")) == 32


def test_mask_covers_long_values_and_roundtrips():
    data = bytes(52)  # D2 (32) || x5 (20), longer than one digest
    masked = mask(data, "key")
    assert masked[32:] != bytes(20)  # regression: tail used to be sent unmasked
    assert mask(masked, "key") == data
    assert len(h_mask(100, "k")) == 100
    assert h_mask(32, "k") != h("k")  # domain-separated from plain h()


def test_xor_rejects_length_mismatch():
    with pytest.raises(ValueError):
        xor_bytes(b"ab", b"a")


def test_nonce_is_160_bits():
    assert len(generate_random_nonce()) == NONCE_LEN == 20


def test_fuzzy_extractor_genuine_and_impostor():
    emb, bio = create_biometric_template(user_seed=11)
    r, sigma = Gen_BIO(bio)
    _, noisy, errors, _ = rescan_biometric(emb, noise_std=0.005)
    assert errors <= FE_T
    assert Rep_BIO(noisy, sigma) == r

    _, other = create_biometric_template(user_seed=12)
    with pytest.raises(ValueError):
        Rep_BIO(other, sigma)


def test_fuzzy_extractor_is_randomized():
    _, bio = create_biometric_template(user_seed=13)
    (r1, s1), (r2, s2) = Gen_BIO(bio), Gen_BIO(bio)
    assert r1 != r2 and s1 != s2


def test_symmetric_roundtrip_and_tamper():
    ct = sym_ENC(b"k" * 32, b"secret")
    assert sym_DEC(b"k" * 32, ct) == b"secret"
    tampered = ct[:-1] + bytes([ct[-1] ^ 1])
    with pytest.raises(InvalidTag):
        sym_DEC(b"k" * 32, tampered)
    with pytest.raises(InvalidTag):
        sym_DEC(b"j" * 32, ct)


def test_ecies_roundtrip():
    sk = ECCurveSim.generate_private_key()
    pem = ECCurveSim.serialize_public_key(ECCurveSim.derive_public_key(sk))
    assert asym_DEC(sk, asym_ENC(pem, b"RID||D1")) == b"RID||D1"


def test_point_encoding_and_ecdh_agreement():
    a, b = ECCurveSim.generate_private_key(), ECCurveSim.generate_private_key()
    A = ECCurveSim.point_from_bytes(ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(a)))
    assert len(ECCurveSim.point_to_bytes(A)) == 33
    assert ECCurveSim.derive_shared_secret(b, A) == ECCurveSim.derive_shared_secret(
        a, ECCurveSim.derive_public_key(b)
    )
    with pytest.raises(ValueError):
        ECCurveSim.point_from_bytes(b"\x05" * 33)  # invalid SEC1 prefix


def test_private_key_pem_roundtrip():
    sk = ECCurveSim.generate_private_key()
    again = ECCurveSim.deserialize_private_key(ECCurveSim.serialize_private_key(sk))
    assert ECCurveSim.private_scalar_bytes(again) == ECCurveSim.private_scalar_bytes(sk)
