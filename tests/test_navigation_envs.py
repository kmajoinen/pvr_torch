"""First-person navigation envs through make_env (builder: frames,
configs/env/miniworld_pixels|vizdoom_pixels|craftium_pixels.yaml,
src/sac_utils.py): frames at image_size, discrete actions, ViZDoom's timeouts
and Craftium's as truncations (ViZDoom's with a real last frame), success
where a task ends only at its goal, Craftium's Luanti process finding its
libraries and cleaning up after itself.

Each family is skipped unless its package is installed. MiniWorld also needs
libGLU and libEGL, Craftium libEGL (apt libglu1-mesa libegl1)."""

import ctypes
import glob
import os

import gymnasium as gym
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from src.sac_utils import _GoalSuccess, _import_miniworld, _success_fn_for, make_env

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))


def _env(name, *overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config_discrete",
                      overrides=[f"env={name}", "embedding=none", "env.image_size=64", *overrides])
    return make_env(cfg, None, wrap_encoder=False)


def _needs_libs(*names):
    for name in names:
        try:
            ctypes.CDLL(name)
        except OSError:
            pytest.skip(f"{name} not found (apt libglu1-mesa libegl1)")


# ── MiniWorld ────────────────────────────────────────────────────────────────


@pytest.fixture
def miniworld():
    _needs_libs("libGLU.so.1", "libEGL.so.1")
    try:
        _import_miniworld()                                      # headless switch first, as make_env does
    except ImportError:
        pytest.skip("miniworld not installed")


def test_miniworld_frames_and_seeded_layouts(miniworld):
    env = _env("miniworld_pixels")
    assert env.observation_space.shape == (64, 64, 3) and env.action_space == gym.spaces.Discrete(3)
    # Rendered at MiniWorld's own 4:3 (its horizontal field of view follows the aspect), then squashed.
    assert env.unwrapped.observation_space.shape == (64, 85, 3)
    starts = {}
    for seed in (3, 3, 4):
        obs, _ = env.reset(seed=seed)
        u = env.unwrapped
        starts.setdefault(seed, []).append((u.agent.pos.copy(), u.box.pos.copy()))
    assert obs.shape == (64, 64, 3) and obs.dtype == np.uint8
    (a, b), (c,) = starts[3], starts[4]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))     # same seed, same agent and box
    assert not np.array_equal(a[0], c[0])


def test_miniworld_timeout_is_a_truncation_and_records_episodes(miniworld):
    env = _env("miniworld_pixels")
    env.reset(seed=0)
    for t in range(250):
        _, _, terminated, truncated, info = env.step(0)        # turn left forever: never reaches the box
        if terminated or truncated:
            break
    assert truncated and not terminated and t == 249
    assert info["episode"]["l"] == 250 and info["success"] is False


class _Stub(gym.Env):
    observation_space = gym.spaces.Box(0, 1, (1,))
    action_space = gym.spaces.Discrete(2)

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)

    def reset(self, *, seed=None, options=None):
        return np.zeros(1), {}

    def step(self, action):
        reward, terminated, truncated = self.outcomes.pop(0)
        return np.zeros(1), reward, terminated, truncated, {}


_OUTCOMES = [(0.0, False, False), (0.0, False, True), (0.9, True, False), (0.0, True, False),
             (-1.0, True, False), (0.9, True, True)]   # (reward, terminated, truncated); the last: goal on the last step


def test_success_is_reaching_the_goal():
    env = _GoalSuccess(_Stub(_OUTCOMES))                         # MiniWorld, MyWayHome: a positive reward
    env.reset()
    assert [env.step(0)[-1]["success"] for _ in _OUTCOMES] == [False, False, True, False, False, True]
    env = _GoalSuccess(_Stub(_OUTCOMES), any_reward=True)        # Craftium Room: -1 on that step too
    env.reset()
    assert [env.step(0)[-1]["success"] for _ in _OUTCOMES] == [False, False, True, True, True, True]
    for env_id in ("MiniWorld-FourRooms-v0", "VizdoomMyWayHome-v1", "Craftium/Room-v0", "Craftium/SmallRoom-v0"):
        success = _success_fn_for(env_id)
        assert success([{"success": False}, {"success": True}]) == 1.0
        assert success([{"success": False}] * 3) == 0.0
    for env_id in ("VizdoomHealthGathering-v1", "Craftium/ProcDungeons-v0"):
        assert _success_fn_for(env_id) is None


# ── ViZDoom ──────────────────────────────────────────────────────────────────


def test_vizdoom_screen_only_at_image_size_seeded(tmp_path, monkeypatch):
    pytest.importorskip("vizdoom")
    monkeypatch.chdir(tmp_path)                                  # ViZDoom writes _vizdoom.ini and _vizdoom/ here
    env = _env("vizdoom_pixels")
    assert env.observation_space.shape == (64, 64, 3) and isinstance(env.action_space, gym.spaces.Discrete)
    a, _ = env.reset(seed=5)
    b, _ = env.reset(seed=5)
    c, _ = env.reset(seed=6)
    assert a.shape == (64, 64, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_vizdoom_timeout_is_a_truncation_with_the_last_frame(tmp_path, monkeypatch):
    pytest.importorskip("vizdoom")
    monkeypatch.chdir(tmp_path)                                  # ViZDoom writes _vizdoom.ini and _vizdoom/ here
    env = _env("vizdoom_pixels", "+env.kwargs.episode_timeout=40")   # 40 tics: 10 steps at frame_skip 4
    obs, _ = env.reset(seed=0)
    for t in range(20):
        prev = obs
        obs, _, terminated, truncated, info = env.step(0)
        if terminated or truncated:
            break
    assert truncated and not terminated and t == 9
    assert obs.any() and np.array_equal(obs, prev)               # not ViZDoom's black frame
    assert info["episode"]["l"] == 10 and info["success"] is False


# ── Craftium ─────────────────────────────────────────────────────────────────


def test_craftium_is_refused_by_default():
    # Its dynamics depend on wall-clock frame time: no run without opting in.
    with pytest.raises(ValueError, match="allow_wallclock_dynamics"):
        _env("craftium_pixels")


def test_craftium_starts_steps_and_cleans_up(tmp_path, monkeypatch):
    pytest.importorskip("craftium")
    _needs_libs("libEGL.so.1")
    monkeypatch.chdir(tmp_path)                                  # run directories land here
    env = _env("craftium_pixels", "env.id=Craftium/SmallRoom-v0", "env.allow_wallclock_dynamics=true")
    try:
        mt = env.unwrapped.mt
        # Luanti gets this process's environment, not just SDL_VIDEODRIVER.
        assert mt.proc_env["SDL_VIDEODRIVER"] == "offscreen" and mt.proc_env.get("PATH") == os.environ["PATH"]
        assert env.unwrapped.spec.kwargs["sync_mode"] is True
        obs, _ = env.reset(seed=0)
        assert obs.shape == (64, 64, 3) and obs.dtype == np.uint8 and env.action_space == gym.spaces.Discrete(4)
        for _ in range(5):
            obs, reward, terminated, truncated, _ = env.step(1)  # forward
        assert reward == -1.0 and obs.shape == (64, 64, 3)
        assert glob.glob(str(tmp_path / "luanti-run-*"))
    finally:
        env.close()
    assert not glob.glob(str(tmp_path / "luanti-run-*"))
    env.close()                                                  # again, as at exit: harmless


def test_craftium_timeout_is_a_truncation(tmp_path, monkeypatch):
    # With -1 per step and no clock in the observation, a timeout taken for
    # the end of the task would make late states look cheaper than early
    # ones, and reaching the block indistinguishable from running out of time.
    pytest.importorskip("craftium")
    _needs_libs("libEGL.so.1")
    monkeypatch.chdir(tmp_path)
    env = _env("craftium_pixels", "env.id=Craftium/SmallRoom-v0", "+env.kwargs.max_timesteps=10",
               "env.allow_wallclock_dynamics=true")
    try:
        env.reset(seed=0)
        for t in range(20):
            _, _, terminated, truncated, info = env.step(0)      # no-op: never reaches the block
            if terminated or truncated:
                break
        assert truncated and not terminated and t == 9
        assert info["episode"]["l"] == 10 and info["success"] is False
    finally:
        env.close()
