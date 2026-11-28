"""
Cryptographic building blocks used by every party.

h(.)            one-way hash (SHA-256 over length-prefixed fields)
mask / h_mask   XOR masking with a hash stream of any length
Gen_BIO/Rep_BIO fuzzy extractor (Reed-Solomon code offset) for biometrics
sym_ENC/DEC     AES-256-GCM;  asym_ENC/DEC  ECIES on P-256
ECCurveSim      elliptic-curve keys, points and ECDH
"""

import hashlib
import os
import secrets

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from reedsolo import RSCodec

from config import NONCE_LEN


# ---------------------------------------------------------
# Simulated Parameters for Elliptic Curve Cryptography
# Using SECP256R1 as it's a standard curve supported widely
# ---------------------------------------------------------
class ECCurveSim:
    """Elliptic-curve operations on P-256 (SECP256R1): keys, point encoding, ECDH."""

    @staticmethod
    def generate_private_key():
        """Generates a random private key x in Z_q*"""
        return ec.generate_private_key(ec.SECP256R1())

    @staticmethod
    def derive_public_key(private_key):
        """Computes x * P"""
        return private_key.public_key()

    @staticmethod
    def derive_shared_secret(private_key, peer_public_key):
        """Computes a shared secret using ECDH"""
        return private_key.exchange(ec.ECDH(), peer_public_key)

    @staticmethod
    def serialize_public_key(public_key):
        return public_key.public_bytes(
            encoding=serialization.Encoding.PEM, format=serialization.PublicFormat.SubjectPublicKeyInfo
        ).decode("utf-8")

    @staticmethod
    def deserialize_public_key(pem_string):
        return serialization.load_pem_public_key(pem_string.encode("utf-8"))

    @staticmethod
    def point_to_bytes(public_key):
        """Compressed SEC1 encoding of a curve point (33 bytes), e.g. D5 = x6 * P"""
        return public_key.public_bytes(
            encoding=serialization.Encoding.X962, format=serialization.PublicFormat.CompressedPoint
        )

    @staticmethod
    def point_from_bytes(data):
        """Parses a compressed point; raises ValueError if it is not on the curve."""
        return ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), data)

    @staticmethod
    def private_scalar_bytes(private_key):
        """Returns the secret scalar sk in Z_q as 32 big-endian bytes (for use inside h(.))"""
        return private_key.private_numbers().private_value.to_bytes(32, "big")

    @staticmethod
    def serialize_private_key(private_key):
        return private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )

    @staticmethod
    def deserialize_private_key(pem_bytes):
        return serialization.load_pem_private_key(pem_bytes, password=None)


# ---------------------------------------------------------
# Hash Function h(.)
# ---------------------------------------------------------
def h(*args):
    """
    Simulates the paper's one-way collision-resistant hash function h(·).
    Concatenates all string/bytes arguments securely using length-prefixing
    and returns a SHA-256 byte digest.
    """
    hasher = hashlib.sha256()
    for arg in args:
        if isinstance(arg, str):
            arg_bytes = arg.encode("utf-8")
        elif isinstance(arg, bytes):
            arg_bytes = arg
        else:
            arg_bytes = str(arg).encode("utf-8")

        # Length-prefixing to prevent concatenation collisions
        hasher.update(len(arg_bytes).to_bytes(4, byteorder="big"))
        hasher.update(arg_bytes)

    return hasher.digest()


# ---------------------------------------------------------
# Fuzzy Extractor Simulation (Gen & Rep)
# ---------------------------------------------------------
# True Fuzzy Extractor Settings (Code Offset Construction)
FE_N = 32  # Biometric vector size (bytes)
# 20 parity symbols correct up to 10 byte errors out of 32, leaving FE_K = 12
# random message bytes (96 bits) in each codeword. Chosen with eval/biometric_roc.py:
# genuine re-scans rarely exceed 10 errors, impostors are never closer than ~18.
FE_ECC_SYMBOLS = 20
FE_T = FE_ECC_SYMBOLS // 2  # correctable byte errors
FE_K = FE_N - FE_ECC_SYMBOLS
rs_codec = RSCodec(FE_ECC_SYMBOLS)


def Gen_BIO(bio_data):
    """
    Generates Biometric Key (r_i) and Helper Data (sigma_i).
    Uses Reed-Solomon Code Offset construction for a True Fuzzy Extractor.
    """
    bio_bytes = bio_data.encode("utf-8") if isinstance(bio_data, str) else bio_data

    # Pad or truncate to strictly N bytes
    bio_bytes = bio_bytes.ljust(FE_N, b"\x00")[:FE_N]

    # Generate random message m
    m = os.urandom(FE_K)

    # Encode into valid codeword c
    c = bytes(rs_codec.encode(m))

    # Secure Sketch Helper data sigma_i = w XOR c
    sigma_i = xor_bytes(bio_bytes, c)

    # Key r_i = Hash(c)
    r_i = hashlib.sha256(c).digest()

    return r_i, sigma_i


def Rep_BIO(bio_data_noisy, sigma_i):
    """
    Reproduces Biometric Key (r_i) from Noisy Biometric Input and Helper Data.
    """
    bio_bytes_noisy = bio_data_noisy.encode("utf-8") if isinstance(bio_data_noisy, str) else bio_data_noisy

    bio_bytes_noisy = bio_bytes_noisy.ljust(FE_N, b"\x00")[:FE_N]

    # Compute noisy codeword c' = w' XOR sigma_i
    c_prime = xor_bytes(bio_bytes_noisy, sigma_i)

    # Decode c' to recover original message m
    try:
        m, _, _ = rs_codec.decode(c_prime)
    except Exception as e:
        raise ValueError("Fuzzy Extractor Error: Too much noise in biometric data to recover key.") from e

    # Re-encode to get exact original error-free codeword c
    c = bytes(rs_codec.encode(m))

    r_i = hashlib.sha256(c).digest()
    return r_i


# ---------------------------------------------------------
# Fuzzy Extractor for real face embeddings (Gen & Rep)
# ---------------------------------------------------------
# A face embedding from a camera is a 128-number vector (biometric_camera.py).
# Two captures of the same face differ a little in every dimension, so byte-level
# Reed-Solomon (above) does not fit. Instead, a fuzzy commitment over bits:
#   Gen: keep the FACE_BITS dimensions furthest from the population average
#        (their positions are public helper data), turn each into one bit, and
#        XOR the bits with a random BCH codeword c.  r_i = h(bits || salt).
#   Rep: re-read those dimensions from a new capture, XOR with the sketch, and
#        let the BCH decoder correct up to t flipped bits to get c back; the
#        enrolled bits then follow exactly as sketch XOR c.
# sigma_i = FACE_MAGIC || salt (FACE_SALT_LEN bytes) || positions (FACE_BITS bytes)
#           || sketch (packed bits)
#
# r_i is derived from the enrolled bits, not from the codeword. h(c) would cap the
# key at the code dimension k -- BCH(63, 16) gives 2^16 possible keys whatever the
# face contributes -- and the device's stored (HRID_i, HD1, UG_i) are only as hard
# to guess off-line as r_i is: that is Theorem 1's 2^lb |D| term, measured in
# bench/key_entropy.py. Rep recovers the enrolled bits exactly, so hashing those
# instead bounds lb by the min-entropy of the biometric rather than by k, for the
# same work and the same helper data.
#
# The salt is public and adds no secrecy; it restores the one property the codeword
# derivation did give, that two enrolments of the same face at two servers yield
# unrelated keys, so a server that learns r_i learns nothing about the other's.
FACE_MAGIC = b"F2"
FACE_SALT_LEN = 16
_bch = None


def _face_code():
    """BCH(FACE_BITS, FACE_BCH_K) code; built on first use (galois is only needed for camera mode)."""
    global _bch
    if _bch is None:
        import galois

        from config import FACE_BCH_K, FACE_BITS

        _bch = galois.BCH(FACE_BITS, FACE_BCH_K)
    return _bch


def face_code_capacity():
    """Number of flipped bits the face fuzzy extractor tolerates."""
    return _face_code().t


def Gen_FACE(template):
    """
    Enrolls a centred face template (1-D array, see biometric_camera.template).

    Returns:
        (r_i, sigma_i): the 32-byte biometric key and the public helper data.
    """
    import numpy as np

    code = _face_code()
    GF = code.field  # GF(2)
    positions = np.argsort(-np.abs(template))[: code.n].astype(np.uint8)
    bits = GF((template[positions] > 0).astype(np.uint8))
    message = GF(np.frombuffer(os.urandom(code.k), dtype=np.uint8) & 1)
    codeword = code.encode(message)
    sketch = bits + codeword  # addition in GF(2) is XOR
    salt = os.urandom(FACE_SALT_LEN)
    r_i = hashlib.sha256(np.packbits(np.asarray(bits)).tobytes() + salt).digest()
    sigma_i = FACE_MAGIC + salt + positions.tobytes() + np.packbits(np.asarray(sketch)).tobytes()
    return r_i, sigma_i


def Rep_FACE(template, sigma_i):
    """
    Reproduces r_i from a new capture. Raises ValueError if more than t bits differ
    (a different face, or a capture too unlike the enrolment).
    """
    import numpy as np

    code = _face_code()
    if not sigma_i.startswith(FACE_MAGIC):
        raise ValueError("Helper data is not for the face fuzzy extractor")
    body = sigma_i[len(FACE_MAGIC) :]
    salt, body = body[:FACE_SALT_LEN], body[FACE_SALT_LEN:]
    positions = np.frombuffer(body[: code.n], dtype=np.uint8)
    sketch_bits = np.unpackbits(np.frombuffer(body[code.n :], dtype=np.uint8))[: code.n]
    GF = code.field  # GF(2)
    bits = GF((template[positions] > 0).astype(np.uint8))
    noisy_codeword = bits + GF(sketch_bits)
    message, n_errors = code.decode(noisy_codeword, errors=True)
    if n_errors < 0:
        raise ValueError("Fuzzy Extractor Error: face does not match the enrolled face.")
    codeword = code.encode(message)
    bits_enrolled = GF(sketch_bits) + codeword  # sketch XOR c returns the enrolled bits
    return hashlib.sha256(np.packbits(np.asarray(bits_enrolled)).tobytes() + salt).digest()


def is_face_helper(sigma_i):
    """True if sigma_i was produced by Gen_FACE (camera), False for the simulated Gen_BIO."""
    return sigma_i.startswith(FACE_MAGIC)


# ---------------------------------------------------------
# Symmetric Encryption ENC / DEC
# ---------------------------------------------------------
def derive_symmetric_key(key_material):
    """Derive a 32-byte AES key from string/bytes key_material using HKDF"""
    if isinstance(key_material, str):
        key_material = key_material.encode("utf-8")
    hkdf = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"metaverse-auth")
    return hkdf.derive(key_material)


def sym_ENC(key_material, plaintext_bytes):
    """
    Simulates ENC_K(Data).
    Uses AES-256-GCM. Returns (iv + ciphertext + tag) as raw bytes.
    """
    key = derive_symmetric_key(key_material)
    iv = os.urandom(12)
    cipher = Cipher(algorithms.AES(key), modes.GCM(iv))
    encryptor = cipher.encryptor()

    if isinstance(plaintext_bytes, str):
        plaintext_bytes = plaintext_bytes.encode("utf-8")

    ciphertext = encryptor.update(plaintext_bytes) + encryptor.finalize()
    return iv + encryptor.tag + ciphertext


def sym_DEC(key_material, encrypted_bytes):
    """
    Simulates DEC_K(Ciphertext). Returns decrypted bytes.
    """
    key = derive_symmetric_key(key_material)

    iv = encrypted_bytes[:12]
    tag = encrypted_bytes[12:28]
    ciphertext = encrypted_bytes[28:]

    cipher = Cipher(algorithms.AES(key), modes.GCM(iv, tag))
    decryptor = cipher.decryptor()
    plaintext = decryptor.update(ciphertext) + decryptor.finalize()

    return plaintext


# ---------------------------------------------------------
# Asymmetric Encryption ECIES
# ---------------------------------------------------------
def asym_ENC(peer_public_key, plaintext_bytes):
    """
    Encrypts data using Elliptic Curve Integrated Encryption Scheme (ECIES).
    """
    if isinstance(peer_public_key, str):
        peer_public_key = ECCurveSim.deserialize_public_key(peer_public_key)

    ephemeral_private_key = ECCurveSim.generate_private_key()
    ephemeral_public_key = ECCurveSim.derive_public_key(ephemeral_private_key)

    shared_secret = ECCurveSim.derive_shared_secret(ephemeral_private_key, peer_public_key)

    hkdf = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"ecies-kdf")
    symmetric_key = hkdf.derive(shared_secret)

    iv = os.urandom(12)
    cipher = Cipher(algorithms.AES(symmetric_key), modes.GCM(iv))
    encryptor = cipher.encryptor()
    ciphertext = encryptor.update(plaintext_bytes) + encryptor.finalize()

    ephemeral_pub_bytes = ephemeral_public_key.public_bytes(
        encoding=serialization.Encoding.X962, format=serialization.PublicFormat.CompressedPoint
    )

    return ephemeral_pub_bytes + iv + encryptor.tag + ciphertext


def asym_DEC(private_key, encrypted_bytes):
    """
    Decrypts ECIES encrypted data.
    """
    # X962 Compressed SECP256R1 points are exactly 33 bytes
    ephemeral_pub_bytes = encrypted_bytes[:33]
    iv = encrypted_bytes[33:45]
    tag = encrypted_bytes[45:61]
    ciphertext = encrypted_bytes[61:]

    ephemeral_public_key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), ephemeral_pub_bytes)

    shared_secret = ECCurveSim.derive_shared_secret(private_key, ephemeral_public_key)

    hkdf = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"ecies-kdf")
    symmetric_key = hkdf.derive(shared_secret)

    cipher = Cipher(algorithms.AES(symmetric_key), modes.GCM(iv, tag))
    decryptor = cipher.decryptor()
    return decryptor.update(ciphertext) + decryptor.finalize()


# ---------------------------------------------------------
# XOR string simulation (⊕)
# ---------------------------------------------------------
def xor_bytes(b1, b2):
    """
    Strict bitwise XOR on two equal-length byte arrays.
    Unequal lengths are rejected: zero-padding the shorter operand would
    leave the tail of the longer one unmasked on the wire.
    """
    if not isinstance(b1, bytes) or not isinstance(b2, bytes):
        raise ValueError("xor_bytes requires bytes as input")
    if len(b1) != len(b2):
        raise ValueError(f"xor_bytes length mismatch: {len(b1)} != {len(b2)}")

    return bytes(a ^ b for a, b in zip(b1, b2, strict=True))


def h_mask(length, *args):
    """
    Expands h(args) to `length` bytes for XOR-masking values longer than one
    digest (e.g. MS1 = (avt_i || x4) XOR h(RID_i || D1 || T1)).
    Counter-mode expansion: h(0 || args) || h(1 || args) || ...
    For length <= 32 the first block is still domain-separated from plain h().
    """
    out = b""
    counter = 0
    while len(out) < length:
        out += h(counter.to_bytes(4, "big"), *args)
        counter += 1
    return out[:length]


def mask(data, *args):
    """XOR `data` with h_mask(len(data), *args). Self-inverse: mask(mask(d, k), k) == d."""
    return xor_bytes(data, h_mask(len(data), *args))


def generate_random_nonce(length=NONCE_LEN):
    """Simulates selecting a random number x_i from Z_q* (160 bits, paper Section VI-C)"""
    return secrets.token_bytes(length)
