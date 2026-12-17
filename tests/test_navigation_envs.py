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
                      overrides=[f"env={name}", "embedding=none", "++env.image_size=64", *overrides])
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


def test_miniworld_state_is_the_agents_pose_and_the_box(miniworld):
    env = _env("miniworld_state")
    assert env.observation_space.shape == (6,) and env.action_space == gym.spaces.Discrete(3)
    a, _ = env.reset(seed=3)
    b, _ = env.reset(seed=3)
    c, _ = env.reset(seed=4)
    assert a.dtype == np.float32 and np.array_equal(a, b) and not np.array_equal(a, c)
    a = c                                                        # the episode the env is in now
    u = env.unwrapped                                            # FourRooms spans -7..7 in x and z
    assert a[[0, 1]] == pytest.approx(u.agent.pos[[0, 2]] / 7, abs=1e-6)
    assert a[[4, 5]] == pytest.approx(u.box.pos[[0, 2]] / 7, abs=1e-6)
    assert a[2:4] == pytest.approx([np.cos(u.agent.dir), np.sin(u.agent.dir)], abs=1e-6)
    obs, *_ = env.step(0)                                        # turn left: same place, new heading
    assert obs[[0, 1, 4, 5]] == pytest.approx(a[[0, 1, 4, 5]]) and not np.allclose(obs[2:4], a[2:4])
    for _ in range(50):
        obs, *_ = env.step(2)                                    # forward, into a wall eventually
    assert np.all(np.abs(obs) <= 1) and obs[[4, 5]] == pytest.approx(a[[4, 5]])


def test_miniworld_state_matches_the_pixel_envs_episodes(miniworld):
    # Same seed, same episode: the state env is the pixel env with another observation.
    s, p = _env("miniworld_state"), _env("miniworld_pixels")
    s.reset(seed=7), p.reset(seed=7)
    assert np.allclose(s.unwrapped.agent.pos, p.unwrapped.agent.pos)
    assert np.allclose(s.unwrapped.box.pos, p.unwrapped.box.pos)


def _one_step_episodes(env, n):
    out = []
    for _ in range(n):
        env.reset()
        out.append(env.step(0)[-1]["success"])
    return out


def test_success_is_reaching_the_goal():
    env = _GoalSuccess(_Stub(_OUTCOMES))                         # MiniWorld, MyWayHome: a positive reward
    assert _one_step_episodes(env, len(_OUTCOMES)) == [False, False, True, False, False, True]
    env = _GoalSuccess(_Stub(_OUTCOMES), any_reward=True)        # Craftium Room: -1 on that step too
    assert _one_step_episodes(env, len(_OUTCOMES)) == [False, False, True, True, True, True]


def test_success_counts_a_goal_reward_paid_before_the_ending_step():
    # MyWayHome: the vest's +1 on the last tic of a step, the level's end on the next step's first tic.
    env = _GoalSuccess(_Stub([(-0.0004, False, False), (0.9996, False, False), (-0.0001, True, False),
                              (-0.0004, False, False), (-0.0001, True, False)]))
    env.reset()
    assert [env.step(0)[-1]["success"] for _ in range(3)] == [False, False, True]
    env.reset()                                                  # a new episode forgets the last one's reward
    assert [env.step(0)[-1]["success"] for _ in range(2)] == [False, False]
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


def test_vizdoom_state_is_the_players_pose_and_velocity(tmp_path, monkeypatch):
    pytest.importorskip("vizdoom")
    from vizdoom import GameVariable as G
    monkeypatch.chdir(tmp_path)
    env = _env("vizdoom_state", "+env.kwargs.episode_timeout=200")      # 50 steps
    assert env.observation_space.shape == (6,) and isinstance(env.action_space, gym.spaces.Discrete)
    a, _ = env.reset(seed=5)
    b, _ = env.reset(seed=5)
    c, _ = env.reset(seed=6)
    assert a.dtype == np.float32 and np.array_equal(a, b) and not np.array_equal(a, c)   # seeded starts
    game = env.unwrapped.game
    forward = game.get_available_buttons().index(next(x for x in game.get_available_buttons()
                                                       if x.name == "MOVE_FORWARD")) + 1   # 0 is no-op
    for t in range(60):
        prev = obs if t else a
        obs, _, terminated, truncated, info = env.step(forward if t < 5 else 0)
        if t == 4:
            x = (game.get_game_variable(G.POSITION_X) - 640) / 480
            assert obs[0] == pytest.approx(x, abs=1e-5) and np.hypot(obs[4], obs[5]) > 0.1    # moving
            assert np.hypot(obs[2], obs[3]) == pytest.approx(1, abs=1e-5)
        if terminated or truncated:
            break
    assert truncated and not terminated and t == 49
    assert np.array_equal(obs, prev)                                     # the last state, not zeros
    assert np.all(np.abs(obs[:2]) <= 1.05)


def test_vizdoom_state_refuses_other_scenarios(tmp_path, monkeypatch):
    pytest.importorskip("vizdoom")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="MyWayHome"):
        _env("vizdoom_state", "env.id=VizdoomHealthGathering-v1", "~env.kwargs")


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


def test_craftium_restarts_a_bloated_luanti_at_a_reset(tmp_path, monkeypatch):
    # Luanti leaks about a frame per step: past MAX_LUANTI_GB a reset starts a fresh process.
    pytest.importorskip("craftium")
    pytest.importorskip("psutil")
    _needs_libs("libEGL.so.1")
    from src.sac_utils import _CraftiumAdapter
    monkeypatch.chdir(tmp_path)
    env = _env("craftium_pixels", "env.id=Craftium/SmallRoom-v0", "env.allow_wallclock_dynamics=true")
    adapter = env
    while not isinstance(adapter, _CraftiumAdapter):
        adapter = adapter.env
    try:
        env.reset(seed=0)
        first = env.unwrapped.mt.proc.pid
        env.step(1)
        env.reset(seed=1)                                        # under the cap: soft reset, same process
        assert env.unwrapped.mt.proc.pid == first and adapter.restarts == 0
        monkeypatch.setattr(_CraftiumAdapter, "MAX_LUANTI_GB", 0.0)
        obs, _ = env.reset(seed=2)
        assert env.unwrapped.mt.proc.pid != first and adapter.restarts == 1
        assert obs.shape == (64, 64, 3) and obs.any()
        obs, reward, *_ = env.step(1)
        assert reward == -1.0 and obs.any()
    finally:
        env.close()
    assert not glob.glob(str(tmp_path / "luanti-run-*"))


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
