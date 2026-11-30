"""Shadow Dexterous Hand through make_env (configs/env/shadow_hand_*.yaml,
src/sac_utils.py): frames at image_size with the goal drawn in, state with the
goals included, seeded goals shared by the training and evaluation envs,
episodes truncated (never terminated) and recorded, success at the last step."""

import os

import numpy as np
import pytest

pytest.importorskip("gymnasium_robotics")
os.environ.setdefault("MUJOCO_GL", "osmesa")

from hydra import compose, initialize_config_dir

from src.sac_utils import _success_fn_for, make_env

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))


def _env(name, *overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config_xqc", overrides=[f"env={name}", "embedding=none", *overrides])
    return make_env(cfg, None, wrap_encoder=False)


def test_pixels_render_at_image_size_with_the_goal_in_the_frame():
    env = _env("shadow_hand_pixels", "env.image_size=128")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (128, 128, 3) and obs.dtype == np.uint8 and env.action_space.shape == (20,)
    u = env.unwrapped

    def changed(a, b):                              # pixels that clearly changed (software rendering
        return int((np.abs(a.astype(int) - b.astype(int)).max(-1) > 40).sum())   # isn't bit-reproducible)

    same = u.render()                               # the same state again: rendering noise only
    u.goal = u._sample_goal()                       # another target angle: the drawn target turns
    moved = u.render()
    assert changed(moved, obs) > 100 and changed(same, obs) < 10, (changed(moved, obs), changed(same, obs))


_FINGERTIPS = ["robot0:ffdistal", "robot0:mfdistal", "robot0:rfdistal", "robot0:lfdistal", "robot0:thdistal"]


@pytest.mark.parametrize("config, task", [
    ("shadow_hand_pixels", "HandManipulateBlockRotateZDense-v1"),
    ("shadow_hand_pixels", "HandManipulateEggRotateDense-v1"),
    ("shadow_hand_pixels", "HandReachDense-v3"),
    ("shadow_hand_full_pixels", "HandManipulateBlockFullDense-v1"),
    ("shadow_hand_full_pixels", "HandManipulatePenFullDense-v1"),
    ("shadow_hand_pen_pixels", "HandManipulatePenRotateDense-v1"),
])
def test_goal_object_and_fingertips_stay_inside_what_the_encoder_sees(config, task):
    # The encoder sees less than the frame: Resize(256) + CenterCrop(224)
    # drops 6.25% per side, random_shift up to another 4/84. The target (drawn
    # beside or around the hand; Reach: sites at the fingertips), the held
    # object and the fingertips must stay inside the central 78%, at reset
    # (random goal and object orientation) and after a few neutral steps.
    # Each part's pixels: the frame with it minus the frame with it hidden.
    import mujoco
    n = 128
    env = _env(config, f"env.image_size={n}", f"env.id={task}")
    u = env.unwrapped
    m = u.model

    def geoms(bodies):
        return [g for g in range(m.ngeom) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) in bodies]

    parts = {"fingertips": ("geom", geoms(_FINGERTIPS))}
    if task.startswith("HandReach"):
        parts["target"] = ("site", [i for i in range(m.nsite)
                                    if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i) or "").startswith("target")])
    else:
        parts["target"] = ("geom", geoms(["target"]))
        parts["object"] = ("geom", geoms(["object"]))
    lo, hi = int(0.11 * n), n - int(0.11 * n)

    def inside(kind, ids):
        rgba = m.geom_rgba if kind == "geom" else m.site_rgba
        old = rgba[ids].copy()
        shown = u.render().astype(int)
        rgba[ids, 3] = 0.0
        hidden = u.render().astype(int)
        rgba[ids] = old
        mask = np.abs(shown - hidden).max(-1) > 25
        assert mask.sum() > 20
        return mask[lo:hi, lo:hi].sum() / mask.sum()

    for seed in range(6):
        env.reset(seed=seed)
        for phase in ("reset", "after 10 neutral steps"):
            if phase != "reset":
                for _ in range(10):
                    env.step(np.zeros(env.action_space.shape, np.float32))
                if "object" in parts and u.data.body("object").xpos[2] < 0.10:
                    continue                                 # fell out of the hand: out of view is fine
            for name, (kind, ids) in parts.items():
                frac = inside(kind, ids)
                assert frac > 0.99, (seed, phase, name, frac)


def test_state_has_the_goals_and_the_same_seed_gives_the_same_goal():
    a, b = _env("shadow_hand_state", "seed=1"), _env("shadow_hand_state", "seed=1")
    assert a.observation_space.shape == (75,)
    first = {s: a.reset(seed=s)[0] for s in (3, 7)}
    for _ in range(2):
        a.reset()                                   # unseeded (training) resets in between
    assert all(np.array_equal(a.reset(seed=s)[0], first[s]) for s in first)
    assert all(np.array_equal(b.reset(seed=s)[0], first[s]) for s in first)   # train and eval envs agree
    assert not np.array_equal(first[3], first[7])


def test_episodes_are_truncated_recorded_and_report_success():
    env = _env("shadow_hand_state", "seed=1")
    env.reset(seed=0)
    for t in range(200):
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert not terminated
        if truncated:
            break
    assert t == 99 and info["episode"]["l"] == 100 and "is_success" in info
    assert reward < 0                               # dense: minus the distance to the goal


def test_success_is_judged_at_the_last_step():
    for env_id in ("HandManipulateBlockRotateZDense-v1", "HandReachDense-v3"):
        success = _success_fn_for(env_id)
        assert success([{"is_success": 0.0}, {"is_success": 0.0}, {"is_success": 1.0}]) == 1.0
        assert success([{"is_success": 1.0}, {"is_success": 1.0}, {"is_success": 0.0}]) == 0.0
    assert _success_fn_for("AdroitHandDoor-v1")([{"success": False}, {"success": True}]) == 1.0  # Adroit unchanged
