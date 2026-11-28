import json

import pytest

from avatar_sim import AvatarConfig, capture_appearance, forge_appearance


def test_capture_is_deterministic_across_serialization():
    avatar = AvatarConfig.from_seed(1001)
    again = AvatarConfig.from_dict(json.loads(avatar.to_json()))
    assert capture_appearance(again) == capture_appearance(avatar)


def test_distinct_avatars_capture_differently():
    captures = {capture_appearance(AvatarConfig.from_seed(s)) for s in range(500)}
    assert len(captures) == 500


@pytest.mark.parametrize("rel_error", [0.001, 0.01, 0.05])
def test_imperfect_forgery_changes_capture(rel_error):
    avatar = AvatarConfig.from_seed(7)
    assert capture_appearance(forge_appearance(avatar, rel_error, seed=1)) != capture_appearance(avatar)


def test_perfect_clone_captures_identically():
    avatar = AvatarConfig.from_seed(7)
    assert capture_appearance(forge_appearance(avatar, 0.0)) == capture_appearance(avatar)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("geometry"),
        lambda d: d["texture"].__setitem__("skin_rgb", [300, 0, 0]),
        lambda d: d.__setitem__("accessories", [{"name": "jetpack", "offset": [0, 0, 0]}]),
        lambda d: d.__setitem__("accessories", [{"name": "hat", "offset": [0, 0, 0]}] * 4),
    ],
)
def test_malformed_config_rejected(mutate):
    d = AvatarConfig.from_seed(3).to_dict()
    d = json.loads(json.dumps(d))
    mutate(d)
    with pytest.raises(ValueError):
        AvatarConfig.from_dict(d)
