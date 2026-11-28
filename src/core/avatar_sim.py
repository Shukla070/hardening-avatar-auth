"""
Avatar Appearance Simulation Module
====================================
Simulates the rendered avatar appearance Img_i used by the first-image
commitment FI_i = h(Img_i || x3) (paper Section III-D).

The paper builds Img_i from avatar-specific rendered features: geometry,
texture, shading response and accessory configuration. Here an avatar is a
parametric AvatarConfig, and "capturing" it (by SS_j at registration, or by a
peer avatar during interaction) renders those parameters into a canonical,
deterministic feature byte string.

Determinism matters: FI_i is an exact hash, so two captures of the same
unmodified avatar must yield identical bytes. A forged avatar that is merely
close (deepfake / GAN reconstruction) quantizes to different bytes and so
produces a different commitment.
"""

import json
import struct

import numpy as np

# ---------------------------------------------------------
# Parameter space
# ---------------------------------------------------------
# name -> (min, max) for continuous parameters
GEOMETRY_RANGES = {
    "height": (1.40, 2.10),
    "shoulder_width": (0.30, 0.60),
    "head_scale": (0.80, 1.20),
    "limb_ratio": (0.40, 0.60),
}
SHADING_RANGES = {
    "reflectance": (0.0, 1.0),
    "roughness": (0.0, 1.0),
    "subsurface": (0.0, 1.0),
}
TEXTURE_SLOTS = ["skin_rgb", "hair_rgb", "outfit_rgb"]
ACCESSORY_CATALOG = ["glasses", "hat", "headphones", "earrings", "backpack", "scarf", "watch", "wings"]
ACCESSORY_OFFSET_RANGE = (-0.10, 0.10)  # metres, per axis
MAX_ACCESSORIES = 3

# Quantization resolution for continuous features (16-bit per value)
Q_LEVELS = 65535


class AvatarConfig:
    """Parametric description of an avatar as authored by its user."""

    def __init__(self, geometry, texture, shading, accessories):
        self.geometry = geometry  # dict name -> float
        self.texture = texture  # dict slot -> [r, g, b] ints
        self.shading = shading  # dict name -> float
        self.accessories = accessories  # list of {"name": str, "offset": [x, y, z]}

    @classmethod
    def from_seed(cls, seed):
        """Generates a random but reproducible avatar design."""
        rng = np.random.default_rng(seed)
        geometry = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in GEOMETRY_RANGES.items()}
        texture = {slot: [int(c) for c in rng.integers(0, 256, size=3)] for slot in TEXTURE_SLOTS}
        shading = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in SHADING_RANGES.items()}
        n_acc = int(rng.integers(0, MAX_ACCESSORIES + 1))
        names = rng.choice(ACCESSORY_CATALOG, size=n_acc, replace=False)
        accessories = [
            {"name": str(name), "offset": [float(v) for v in rng.uniform(*ACCESSORY_OFFSET_RANGE, size=3)]}
            for name in names
        ]
        return cls(geometry, texture, shading, accessories)

    def to_dict(self):
        return {
            "geometry": self.geometry,
            "texture": self.texture,
            "shading": self.shading,
            "accessories": self.accessories,
        }

    @classmethod
    def from_dict(cls, d):
        """Parses and validates an avatar description received over the network."""
        try:
            geometry = {k: float(d["geometry"][k]) for k in GEOMETRY_RANGES}
            texture = {s: [int(c) for c in d["texture"][s]] for s in TEXTURE_SLOTS}
            shading = {k: float(d["shading"][k]) for k in SHADING_RANGES}
            accessories = [
                {"name": str(a["name"]), "offset": [float(v) for v in a["offset"]]}
                for a in d.get("accessories", [])
            ]
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"Malformed avatar config: {e}") from e

        if any(len(rgb) != 3 or not all(0 <= c <= 255 for c in rgb) for rgb in texture.values()):
            raise ValueError("Malformed avatar config: texture channels must be 3 ints in [0, 255]")
        if len(accessories) > MAX_ACCESSORIES:
            raise ValueError(f"Malformed avatar config: at most {MAX_ACCESSORIES} accessories")
        for a in accessories:
            if a["name"] not in ACCESSORY_CATALOG or len(a["offset"]) != 3:
                raise ValueError(f"Malformed avatar config: bad accessory {a['name']!r}")
        return cls(geometry, texture, shading, accessories)

    def to_json(self):
        return json.dumps(self.to_dict(), sort_keys=True)


def _quantize(value, lo, hi):
    """Maps a float in [lo, hi] to a 16-bit level (clipped)."""
    t = (min(max(value, lo), hi) - lo) / (hi - lo)
    return int(round(t * Q_LEVELS))


def capture_appearance(config):
    """
    Renders an avatar into its canonical appearance feature bytes Img_i.

    Layout (big-endian):
        geometry  : 4 x uint16
        texture   : 3 x (r, g, b) uint8
        shading   : 3 x uint16
        accessory : 1 x uint8 count, then per accessory (sorted by name)
                    uint8 catalog index + 3 x uint16 offsets

    Returns:
        bytes -- identical for identical configs, different for any
        change larger than one quantization step.
    """
    out = bytearray()
    for k, (lo, hi) in GEOMETRY_RANGES.items():
        out += struct.pack(">H", _quantize(config.geometry[k], lo, hi))
    for slot in TEXTURE_SLOTS:
        out += bytes(config.texture[slot])
    for k, (lo, hi) in SHADING_RANGES.items():
        out += struct.pack(">H", _quantize(config.shading[k], lo, hi))

    accessories = sorted(config.accessories, key=lambda a: a["name"])
    out += struct.pack(">B", len(accessories))
    for a in accessories:
        out += struct.pack(">B", ACCESSORY_CATALOG.index(a["name"]))
        for v in a["offset"]:
            out += struct.pack(">H", _quantize(v, *ACCESSORY_OFFSET_RANGE))
    return bytes(out)


def forge_appearance(config, rel_error=0.01, seed=None):
    """
    Simulates an adversary reconstructing a target avatar (deepfake/GAN).

    Continuous parameters get relative Gaussian error `rel_error`, colours get
    +/- a few levels. rel_error=0 models a perfect visual clone -- which still
    fails authentication without the victim's secrets (x3, SK, sk_i).
    """
    rng = np.random.default_rng(seed)
    d = json.loads(config.to_json())
    if rel_error > 0:
        for k in d["geometry"]:
            d["geometry"][k] *= 1 + rng.normal(0, rel_error)
        for k in d["shading"]:
            d["shading"][k] *= 1 + rng.normal(0, rel_error)
        for slot in d["texture"]:
            d["texture"][slot] = [int(np.clip(c + rng.integers(-3, 4), 0, 255)) for c in d["texture"][slot]]
        for a in d["accessories"]:
            a["offset"] = [v + rng.normal(0, rel_error * 0.1) for v in a["offset"]]
    return AvatarConfig.from_dict(d)


# ---------------------------------------------------------
# Demo / Self-Test
# ---------------------------------------------------------
if __name__ == "__main__":
    import hashlib

    print("=" * 60)
    print("Avatar Appearance Simulation -- First-Image Demo")
    print("=" * 60)

    avatar = AvatarConfig.from_seed(1001)
    img = capture_appearance(avatar)
    print(f"\n[Avatar 1001] accessories: {[a['name'] for a in avatar.accessories]}")
    print(f"  Img_i ({len(img)} bytes): {img.hex()}")

    again = capture_appearance(AvatarConfig.from_dict(json.loads(avatar.to_json())))
    print(f"  Re-capture after network round-trip identical? {again == img}")

    print("\n[Forgery attempts against avatar 1001]")
    for err in [0.0, 0.001, 0.01, 0.05]:
        forged = capture_appearance(forge_appearance(avatar, rel_error=err, seed=7))
        diff = sum(a != b for a, b in zip(img, forged, strict=False))
        same = hashlib.sha256(forged).digest() == hashlib.sha256(img).digest()
        print(f"  rel_error={err:<6} differing bytes={diff:<3} same commitment input? {same}")
