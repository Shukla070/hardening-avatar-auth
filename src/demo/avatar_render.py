"""
Avatar Renderer
===============
Renders an AvatarConfig into an SVG picture, so the "first image" that the
first-image commitment FI_i = h(Img_i || x3) is computed over is something a
person can actually look at.

This is a *view* of the same parameters that capture_appearance() quantizes
into Img_i. It is deliberately deterministic: the same config always renders
the same picture, just as it always captures to the same bytes. A forged
avatar (forge_appearance) renders as something a human reads as "the same
person" while quantizing to different bytes -- which is the whole point of
the scheme, and is what makes the deepfake demo legible on screen.

Nothing here feeds the protocol. capture_appearance() in avatar_sim.py
remains the sole source of Img_i.
"""

from avatar_sim import (
    GEOMETRY_RANGES,
    SHADING_RANGES,
    AvatarConfig,
)

CANVAS_W, CANVAS_H = 140, 252
GROUND_Y = 222


def _norm(value, lo, hi):
    """Position of `value` within [lo, hi] as a 0..1 fraction."""
    return (min(max(value, lo), hi) - lo) / (hi - lo)


def _rgb(channels):
    r, g, b = (int(max(0, min(255, c))) for c in channels)
    return f"#{r:02x}{g:02x}{b:02x}"


def _shift(channels, amount):
    """Lightens (amount > 0) or darkens (amount < 0) a colour, for shading."""
    out = []
    for c in channels:
        c = int(c)
        out.append(c + (255 - c) * amount if amount > 0 else c * (1 + amount))
    return _rgb(out)


def _metrics(cfg):
    """Derives pixel geometry from the avatar's parameters."""
    h_t = _norm(cfg.geometry["height"], *GEOMETRY_RANGES["height"])
    total = 120 + 80 * h_t

    head_r = 13 * cfg.geometry["head_scale"]
    shoulder = 13 + 17 * _norm(cfg.geometry["shoulder_width"], *GEOMETRY_RANGES["shoulder_width"])
    leg_len = total * cfg.geometry["limb_ratio"]
    torso_len = max(28.0, total - leg_len - 2 * head_r)

    hip_y = GROUND_Y - leg_len
    shoulder_y = hip_y - torso_len
    head_cy = shoulder_y - head_r * 1.08 - 3

    return {
        "cx": CANVAS_W / 2,
        "head_r": head_r,
        "shoulder": shoulder,
        "hip_y": hip_y,
        "shoulder_y": shoulder_y,
        "head_cy": head_cy,
        "torso_len": torso_len,
        "leg_len": leg_len,
    }


def _defs(cfg, uid):
    """Gradients driven by the shading parameters."""
    refl = _norm(cfg.shading["reflectance"], *SHADING_RANGES["reflectance"])
    rough = _norm(cfg.shading["roughness"], *SHADING_RANGES["roughness"])
    sub = _norm(cfg.shading["subsurface"], *SHADING_RANGES["subsurface"])

    outfit, skin = cfg.texture["outfit_rgb"], cfg.texture["skin_rgb"]
    # Rough surfaces scatter: the highlight is weaker and spread wider.
    hi_stop = 18 + 42 * rough
    hi_alpha = round(0.12 + 0.55 * refl * (1 - 0.5 * rough), 3)

    return f"""  <defs>
    <linearGradient id="outfit{uid}" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{_shift(outfit, hi_alpha * 0.9)}"/>
      <stop offset="{hi_stop:.0f}%" stop-color="{_rgb(outfit)}"/>
      <stop offset="100%" stop-color="{_shift(outfit, -0.28)}"/>
    </linearGradient>
    <radialGradient id="skin{uid}" cx="38%" cy="32%" r="78%">
      <stop offset="0%" stop-color="{_shift(skin, 0.20 + 0.22 * sub)}"/>
      <stop offset="60%" stop-color="{_rgb(skin)}"/>
      <stop offset="100%" stop-color="{_shift(skin, -0.20 + 0.12 * sub)}"/>
    </radialGradient>
  </defs>"""


def _accessories_behind(cfg, m, uid):
    """Accessories drawn behind the body."""
    out = []
    names = {a["name"]: a for a in cfg.accessories}
    cx, sy = m["cx"], m["shoulder_y"]

    if "wings" in names:
        ox, oy, _ = names["wings"]["offset"]
        dx, dy = ox * 60, oy * 60
        span = m["shoulder"] * 2.1
        for sign in (-1, 1):
            out.append(
                f'    <path d="M {cx + sign * m["shoulder"] * 0.6:.1f} {sy + 6 + dy:.1f} '
                f"q {sign * span:.1f} {-span * 0.75:.1f} {sign * span * 0.42:.1f} {span * 0.62:.1f} "
                f"q {-sign * span * 0.36:.1f} {-span * 0.1:.1f} "
                f'{-sign * span * 0.42:.1f} {-span * 0.62:.1f} Z" '
                f'fill="#f4f6fb" stroke="#c9d2e3" stroke-width="1.1" opacity="0.93"/>'
            )
        _ = dx

    if "backpack" in names:
        ox, oy, _ = names["backpack"]["offset"]
        w = m["shoulder"] * 1.5
        out.append(
            f'    <rect x="{cx - w / 2 + ox * 40:.1f}" y="{sy + 8 + oy * 40:.1f}" '
            f'width="{w:.1f}" height="{m["torso_len"] * 0.62:.1f}" rx="6" '
            f'fill="#4a4f5e" stroke="#33374250" stroke-width="1"/>'
        )
    return out


def _accessories_front(cfg, m, uid):
    """Accessories drawn over the body and head."""
    out = []
    names = {a["name"]: a for a in cfg.accessories}
    cx, hy, hr = m["cx"], m["head_cy"], m["head_r"]
    hair = cfg.texture["hair_rgb"]

    if "scarf" in names:
        ox, oy, _ = names["scarf"]["offset"]
        y = m["shoulder_y"] + 2 + oy * 30
        out.append(
            f'    <path d="M {cx - m["shoulder"] * 0.85:.1f} {y:.1f} '
            f"q {m['shoulder'] * 0.85:.1f} 9 {m['shoulder'] * 1.7:.1f} 0 "
            f'q -{m["shoulder"] * 0.85:.1f} 15 -{m["shoulder"] * 1.7:.1f} 0 Z" '
            f'fill="#c4453f" opacity="0.95"/>'
        )
        out.append(
            f'    <rect x="{cx + m["shoulder"] * 0.3 + ox * 26:.1f}" y="{y + 4:.1f}" '
            f'width="7" height="{m["torso_len"] * 0.36:.1f}" rx="3" fill="#a9372f"/>'
        )

    if "hat" in names:
        ox, oy, _ = names["hat"]["offset"]
        by = hy - hr * 0.72 + oy * 34
        out.append(
            f'    <ellipse cx="{cx + ox * 30:.1f}" cy="{by:.1f}" rx="{hr * 1.62:.1f}" ry="{hr * 0.30:.1f}" '
            f'fill="{_shift(hair, -0.42)}"/>'
        )
        out.append(
            f'    <path d="M {cx - hr * 0.94 + ox * 30:.1f} {by:.1f} '
            f'q {hr * 0.94:.1f} {-hr * 1.32:.1f} {hr * 1.88:.1f} 0 Z" fill="{_shift(hair, -0.30)}"/>'
        )

    if "glasses" in names:
        ox, oy, _ = names["glasses"]["offset"]
        ey = hy - hr * 0.10 + oy * 26
        r = hr * 0.36
        gap = hr * 0.46
        for sign in (-1, 1):
            out.append(
                f'    <circle cx="{cx + sign * gap + ox * 22:.1f}" cy="{ey:.1f}" r="{r:.1f}" '
                f'fill="#dfe7f5" fill-opacity="0.34" stroke="#2f3440" stroke-width="1.7"/>'
            )
        out.append(
            f'    <line x1="{cx - gap + r + ox * 22:.1f}" y1="{ey:.1f}" '
            f'x2="{cx + gap - r + ox * 22:.1f}" y2="{ey:.1f}" stroke="#2f3440" stroke-width="1.7"/>'
        )

    if "headphones" in names:
        ox, oy, _ = names["headphones"]["offset"]
        out.append(
            f'    <path d="M {cx - hr * 1.10:.1f} {hy + oy * 20:.1f} '
            f'q 0 {-hr * 1.52:.1f} {hr * 2.20:.1f} 0" fill="none" stroke="#2c303b" stroke-width="3.4"/>'
        )
        for sign in (-1, 1):
            out.append(
                f'    <rect x="{cx + sign * hr * 1.10 - 4 + ox * 18:.1f}" y="{hy - hr * 0.30:.1f}" '
                f'width="8" height="{hr * 0.72:.1f}" rx="3.6" fill="#2c303b"/>'
            )

    if "earrings" in names:
        ox, oy, _ = names["earrings"]["offset"]
        for sign in (-1, 1):
            out.append(
                f'    <circle cx="{cx + sign * hr * 0.94:.1f}" cy="{hy + hr * 0.42 + oy * 18:.1f}" r="2.6" '
                f'fill="#e8c169" stroke="#b9913c" stroke-width="0.7"/>'
            )
        _ = ox

    if "watch" in names:
        ox, oy, _ = names["watch"]["offset"]
        wy = m["shoulder_y"] + m["torso_len"] * 0.80 + oy * 20
        out.append(
            f'    <rect x="{cx + m["shoulder"] * 0.86 + ox * 14:.1f}" y="{wy:.1f}" '
            f'width="7.5" height="6" rx="2" fill="#30343f" stroke="#8e97a8" stroke-width="0.8"/>'
        )
    return out


def render_avatar_svg(config, label=None, uid="", badge=None, badge_color="#2a78d6"):
    """
    Renders `config` (an AvatarConfig or its dict form) to a standalone SVG string.

    label       -- caption under the avatar (e.g. the avatar identity avt_i)
    uid         -- suffix making gradient ids unique when several avatars share a page
    badge       -- short status text shown above the avatar (e.g. "VERIFIED")
    badge_color -- colour of that badge
    """
    cfg = config if isinstance(config, AvatarConfig) else AvatarConfig.from_dict(config)
    m = _metrics(cfg)
    cx = m["cx"]
    skin, hair = cfg.texture["skin_rgb"], cfg.texture["hair_rgb"]
    limb_w = max(5.0, m["shoulder"] * 0.30)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {CANVAS_W} {CANVAS_H}" '
        f'width="100%" role="img" aria-label="{label or "avatar"}">',
        _defs(cfg, uid),
        f'    <ellipse cx="{cx}" cy="{GROUND_Y + 6}" rx="{m["shoulder"] * 1.5:.1f}" ry="5.5" '
        f'fill="#0b0b0b" opacity="0.13"/>',
    ]
    parts += _accessories_behind(cfg, m, uid)

    # Legs
    for sign in (-1, 1):
        parts.append(
            f'    <rect x="{cx + sign * m["shoulder"] * 0.42 - limb_w / 2:.1f}" y="{m["hip_y"]:.1f}" '
            f'width="{limb_w:.1f}" height="{m["leg_len"]:.1f}" rx="{limb_w / 2:.1f}" '
            f'fill="{_shift(cfg.texture["outfit_rgb"], -0.34)}"/>'
        )
    # Torso
    r = min(7.0, m["shoulder"] * 0.34)
    parts.append(
        f'    <path d="M {cx - m["shoulder"]:.1f} {m["shoulder_y"] + r:.1f} '
        f"q 0 {-r:.1f} {r:.1f} {-r:.1f} "
        f"L {cx + m['shoulder'] - r:.1f} {m['shoulder_y']:.1f} "
        f"q {r:.1f} 0 {r:.1f} {r:.1f} "
        f"L {cx + m['shoulder'] * 0.82:.1f} {m['hip_y']:.1f} "
        f'L {cx - m["shoulder"] * 0.82:.1f} {m["hip_y"]:.1f} Z" '
        f'fill="url(#outfit{uid})"/>'
    )
    # Arms
    for sign in (-1, 1):
        ax = cx + sign * (m["shoulder"] - limb_w * 0.30)
        arm_len = m["torso_len"] * 0.80
        parts.append(
            f'    <rect x="{ax - limb_w / 2:.1f}" y="{m["shoulder_y"] + r:.1f}" '
            f'width="{limb_w:.1f}" height="{arm_len:.1f}" rx="{limb_w / 2:.1f}" '
            f'fill="{_shift(cfg.texture["outfit_rgb"], -0.16)}"/>'
        )
        parts.append(
            f'    <circle cx="{ax:.1f}" cy="{m["shoulder_y"] + r + arm_len:.1f}" '
            f'r="{limb_w * 0.50:.1f}" fill="url(#skin{uid})"/>'
        )
    # Neck, head, hair
    parts.append(
        f'    <rect x="{cx - m["head_r"] * 0.30:.1f}" y="{m["head_cy"]:.1f}" '
        f'width="{m["head_r"] * 0.60:.1f}" height="{m["shoulder_y"] - m["head_cy"] + 4:.1f}" '
        f'fill="{_shift(skin, -0.16)}"/>'
    )
    parts.append(
        f'    <circle cx="{cx}" cy="{m["head_cy"]:.1f}" r="{m["head_r"]:.1f}" fill="url(#skin{uid})"/>'
    )
    parts.append(
        f'    <path d="M {cx - m["head_r"]:.1f} {m["head_cy"] - m["head_r"] * 0.16:.1f} '
        f"q {m['head_r']:.1f} {-m['head_r'] * 1.46:.1f} {m['head_r'] * 2:.1f} 0 "
        f"q {-m['head_r'] * 0.42:.1f} {-m['head_r'] * 0.40:.1f} {-m['head_r']:.1f} {-m['head_r'] * 0.30:.1f} "
        f"q {-m['head_r'] * 0.58:.1f} {-m['head_r'] * 0.10:.1f} "
        f'{-m["head_r"]:.1f} {m["head_r"] * 0.30:.1f} Z" '
        f'fill="{_rgb(hair)}"/>'
    )
    # Eyes
    for sign in (-1, 1):
        parts.append(
            f'    <circle cx="{cx + sign * m["head_r"] * 0.36:.1f}" '
            f'cy="{m["head_cy"] - m["head_r"] * 0.10:.1f}" '
            f'r="{max(1.5, m["head_r"] * 0.11):.1f}" fill="#2b2f3a"/>'
        )
    parts += _accessories_front(cfg, m, uid)

    if badge:
        parts.append(
            f'    <rect x="{cx - 34:.1f}" y="6" width="68" height="17" rx="8.5" fill="{badge_color}"/>'
        )
        parts.append(
            f'    <text x="{cx:.1f}" y="18.3" text-anchor="middle" '
            f'font-family="ui-sans-serif,system-ui,sans-serif" '
            f'font-size="9.5" font-weight="700" fill="#ffffff" letter-spacing="0.4">{badge}</text>'
        )
    if label:
        parts.append(
            f'    <text x="{cx:.1f}" y="{GROUND_Y + 24:.1f}" text-anchor="middle" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" '
            f'font-size="10.5" fill="#8a8985">{label}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def describe(config):
    """Human-readable parameter summary, for the UI's detail panels."""
    cfg = config if isinstance(config, AvatarConfig) else AvatarConfig.from_dict(config)
    return {
        "geometry": {k: round(v, 4) for k, v in cfg.geometry.items()},
        "shading": {k: round(v, 4) for k, v in cfg.shading.items()},
        "texture": {k: _rgb(v) for k, v in cfg.texture.items()},
        "accessories": sorted(a["name"] for a in cfg.accessories),
    }


if __name__ == "__main__":
    import sys

    from avatar_sim import capture_appearance, forge_appearance

    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1001
    a = AvatarConfig.from_seed(seed)
    f = forge_appearance(a, rel_error=0.01, seed=7)
    img_a, img_f = capture_appearance(a), capture_appearance(f)
    print(f"seed {seed}: accessories {[x['name'] for x in a.accessories]}")
    print(f"  genuine Img_i : {img_a.hex()}")
    print(f"  forged  Img_i : {img_f.hex()}")
    genuine_svg = render_avatar_svg(
        a, label=f"genuine #{seed}", uid="a", badge="GENUINE", badge_color="#2f8f5b"
    )
    forged_svg = render_avatar_svg(f, label="deepfake", uid="b", badge="FORGED", badge_color="#c4453f")
    print(f"  differing bytes: {sum(x != y for x, y in zip(img_a, img_f, strict=False))}/{len(img_a)}")
    with open("avatar_preview.html", "w") as fh:
        fh.write('<body style="background:#fcfcfb;display:flex;gap:40px;padding:40px">')
        fh.write(f'<div style="width:200px">{genuine_svg}</div>')
        fh.write(f'<div style="width:200px">{forged_svg}</div>')
        fh.write("</body>")
    print("  wrote avatar_preview.html")
