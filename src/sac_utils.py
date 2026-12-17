"""
Env builders, evaluation, and SAC networks for the explicit training loops
(train_sac.py; the env builders and evaluate() are shared with
train_drqv2.py). The replay buffer lives in src/rl/buffer.py. Split out of train_sac.py to keep that file to the training loop
itself -- these pieces are self-contained (no closures over loop-local
training state), so moving them here is a pure reorganization.

The SAC network/update math is adapted from CleanRL's
sac_continuous_action.py (https://github.com/vwxyzjn/cleanrl, MIT license).
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
from omegaconf import DictConfig

from feature_extractor import FrozenEncoderWrapper

LOG_STD_MAX = 2
LOG_STD_MIN = -5


# ------------------------------------------------------------------------------
# Environments
# ------------------------------------------------------------------------------


class ActionRepeat(gym.Wrapper):
    """Repeat each action `repeat` times, summing the rewards and stopping
    early if the episode ends (DrQ-v2 uses 2 on DMC). The builders apply it
    to the base env, below any rendering wrapper, so only the frame the agent
    actually sees is rendered."""

    def __init__(self, env, repeat: int):
        super().__init__(env)
        self.repeat = repeat

    def step(self, action):
        total = 0.0
        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        return obs, total, terminated, truncated, info


def _repeat(env, action_repeat: int):
    return ActionRepeat(env, action_repeat) if action_repeat > 1 else env


def _register_env_ids(env_id: str) -> None:
    """Import the package that registers env_id, if Gymnasium doesn't already
    know it (Pendulum, BipedalWalker: built in, so no MuJoCo/GL import)."""
    if "dm_control" in env_id:
        import shimmy  # noqa: F401  (registers "dm_control/*-v0" ids)
    elif "Gym-Gridworlds" in env_id:
        import gym_gridworlds  # noqa: F401
    elif "Meta-World" in env_id:
        import mujoco
        if int(mujoco.__version__.split(".")[0]) >= 4:
            raise ImportError(
                f"Meta-World 3.0.0 needs MuJoCo 3 (found {mujoco.__version__}): under MuJoCo 4 "
                "building its envs fails in reset_mocap_welds. Install the pinned version: "
                "pip install mujoco==3.8.1 (requirements.txt)")
        import metaworld  # noqa: F401  (registers "Meta-World/MT1" etc.)
    elif env_id.startswith("MiniWorld"):
        _import_miniworld()
    elif env_id.startswith("Vizdoom"):
        from vizdoom import gymnasium_wrapper  # noqa: F401  (registers "Vizdoom*-v1" ids)
    elif env_id.startswith("Craftium"):
        import craftium  # noqa: F401  (registers "Craftium/*-v0" ids)
    elif env_id not in gym.registry:
        import gymnasium_robotics  # noqa: F401  (registers AdroitHand*/FrankaKitchen ids)


def _import_miniworld() -> None:
    """MiniWorld renders through pyglet, whose GL context by default comes from
    an (invisible) X window. Without a display, switch pyglet to headless EGL
    before anything imports pyglet.gl: miniworld's own switch
    (PYOPENGL_PLATFORM=egl) comes too late, as miniworld 2.1.0 imports
    pyglet.gl -- which opens that window -- before reading it. Needs libGLU
    (any mode) and libEGL (headless): apt libglu1-mesa libegl1."""
    if "pyglet.gl" not in sys.modules and (
            not os.environ.get("DISPLAY") or os.environ.get("PYOPENGL_PLATFORM") == "egl"):
        import pyglet
        pyglet.options["headless"] = True
        if "PYGLET_HEADLESS_DEVICE" not in os.environ:
            pyglet.options["headless_device"] = _usable_egl_device()
    import miniworld  # noqa: F401  (registers "MiniWorld-*-v0" ids)


def _usable_egl_device() -> int:
    """pyglet's headless mode renders on EGL device 0 (pyglet.options
    ["headless_device"]) and fails if that device can't be used ("No standard
    config is available"). On a multi-GPU node, SLURM gives the job one GPU,
    and EGL device 0 may be another GPU that the job can't open. Return the
    index of the first device that initializes and offers an OpenGL pbuffer
    config, in pyglet's own device order. MuJoCo picks its device the same
    way (mujoco/egl). Returns 0 if none does, which leaves pyglet's own error.
    PYGLET_HEADLESS_DEVICE overrides the search."""
    from ctypes import byref
    from pyglet.libs.egl import egl, eglext
    n = egl.EGLint()
    if not eglext.eglQueryDevicesEXT(0, None, byref(n)) or n.value == 0:
        return 0
    devices = (eglext.EGLDeviceEXT * n.value)()
    eglext.eglQueryDevicesEXT(n.value, devices, byref(n))
    attribs = (egl.EGLint * 5)(egl.EGL_SURFACE_TYPE, egl.EGL_PBUFFER_BIT,
                               egl.EGL_RENDERABLE_TYPE, egl.EGL_OPENGL_BIT, egl.EGL_NONE)
    for i in range(n.value):
        display = eglext.eglGetPlatformDisplayEXT(eglext.EGL_PLATFORM_DEVICE_EXT, devices[i], None)
        if not display or not egl.eglInitialize(display, None, None):
            continue
        configs = egl.EGLint()
        ok = egl.eglChooseConfig(display, attribs, None, 0, byref(configs)) and configs.value > 0
        egl.eglTerminate(display)
        if ok:
            return i
    return 0


class _GoalSuccess(gym.Wrapper):
    """Records reaching the goal as info["success"] for evaluate(), in tasks
    that end (terminated) only there; time limits are truncations (the
    adapters keep them out of terminated), so terminated alone marks the goal
    -- also when it's reached on the last step, where MiniWorld reports both
    terminated and truncated. MiniWorld's
    navigation tasks and ViZDoom's MyWayHome pay a positive reward on that
    step, which is also required (a MiniWorld task where the episode can end
    otherwise pays nothing). The positive reward may come on an earlier step
    of the episode than the one that ends it: MyWayHome ends one tic after
    the vest's +1, so when the pickup falls on the last tic of a frame_skip
    step, the episode ends on the next step, which pays only the living
    penalty (about a quarter of its successes at frame_skip 4). Craftium's
    Room and SmallRoom pay -1 there as on every other step: any_reward=True.
    Wraps the adapters, so it sees their corrected flags (ViZDoom reports
    timeouts as terminated too)."""

    def __init__(self, env, any_reward: bool = False):
        super().__init__(env)
        self.any_reward = any_reward
        self._paid = False                     # a positive reward so far this episode

    def reset(self, **kwargs):
        self._paid = False
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._paid = self._paid or reward > 0
        hit = terminated and (self.any_reward or self._paid)
        return obs, reward, terminated, truncated, {**info, "success": bool(hit)}


class _VizDoomAdapter(gym.Wrapper):
    """Three fixes for ViZDoom's Gymnasium envs (vizdoom 1.3):
      - observations are a Dict (the screen, plus game variables, depth, ...
        as the scenario's config enables them): keep the screen, (H, W, 3)
        uint8 -- the agent sees pixels only.
      - at the scenario's timeout, step() reports terminated=True as well as
        truncated=True. Clear terminated, so the agent bootstraps through a
        timeout as it does through any other env's time limit.
      - once an episode has ended there is no game state, and the final
        observation is all zeros. Return the last frame instead: the agent
        bootstraps from it after a timeout, and a black frame is one it never
        sees otherwise."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = env.observation_space["screen"]
        self._last = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last = obs["screen"]
        return self._last, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.env.unwrapped.state is not None:
            self._last = obs["screen"]
        return self._last, reward, terminated and not truncated, truncated, info


class _MiniWorldState(gym.Wrapper):
    """MiniWorld from state (builder: state): the agent's position and heading
    and the goal box's position, (x, z, cos dir, sin dir, box x, box z),
    positions scaled to [-1, 1] by the world's bounds. MiniWorld has no
    momentum, so that is the whole state where the layout is fixed per task
    (FourRooms, Hallway, OneRoom, TMaze, YMaze, ThreeRooms, WallGap). The Maze
    tasks draw a new maze each episode, which this leaves out. Other entities
    (ThreeRooms' decorations, WallGap's) never move and aren't included."""

    def __init__(self, env):
        super().__init__(env)
        if not hasattr(env.unwrapped, "box"):
            raise ValueError(f"{env.spec.id if env.spec else env}: no goal box, so no state observation")
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)

    def _state(self):
        u = self.env.unwrapped
        cx, cz = (u.min_x + u.max_x) / 2, (u.min_z + u.max_z) / 2
        hx, hz = (u.max_x - u.min_x) / 2, (u.max_z - u.min_z) / 2
        a, b = u.agent.pos, u.box.pos
        return np.array([(a[0] - cx) / hx, (a[2] - cz) / hz, np.cos(u.agent.dir), np.sin(u.agent.dir),
                         (b[0] - cx) / hx, (b[2] - cz) / hz], np.float32)

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        return self._state(), info

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        return self._state(), reward, terminated, truncated, info


class _VizDoomState(gym.Wrapper):
    """ViZDoom MyWayHome from state (builder: state): the player's position,
    heading and velocity, (x, y, cos angle, sin angle, vx, vy), read from the
    game whether or not the scenario lists them as observations. The vest
    never moves and there is nothing else in the maze, so this is the whole
    state. Positions are centred on the map and scaled to about [-1, 1] (it
    spans x 160-1120, y -704-128), velocities divided by 8 (at most ~7.5 per
    tic). Once an episode has ended there is no game state: the last one
    stands in, as _VizDoomAdapter's last frame does. Other scenarios have
    enemies or items that move or disappear, which this would leave out:
    refused."""

    CENTRE, HALF, SPEED = (640.0, -288.0), (480.0, 416.0), 8.0

    def __init__(self, env):
        super().__init__(env)
        if not env.spec.id.startswith("VizdoomMyWayHome"):
            raise ValueError(f"{env.spec.id}: state observations are MyWayHome's only (its vest is fixed and "
                             "nothing else moves); other scenarios have enemies or items this would leave out")
        from vizdoom import GameVariable as G
        self._vars = (G.POSITION_X, G.POSITION_Y, G.ANGLE, G.VELOCITY_X, G.VELOCITY_Y)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (6,), np.float32)
        self._last = None

    def _state(self):
        u = self.env.unwrapped
        if u.state is None:                                          # the episode has ended
            return self._last
        x, y, angle, vx, vy = (u.game.get_game_variable(v) for v in self._vars)
        rad = np.deg2rad(angle)
        self._last = np.array([(x - self.CENTRE[0]) / self.HALF[0], (y - self.CENTRE[1]) / self.HALF[1],
                               np.cos(rad), np.sin(rad), vx / self.SPEED, vy / self.SPEED], np.float32)
        return self._last

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        return self._state(), info

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        return self._state(), reward, terminated, truncated, info


class _CraftiumAdapter(gym.Wrapper):
    """Three fixes for Craftium (0.0.1), which runs Luanti as a subprocess:
      - headless, it starts that process with env={"SDL_VIDEODRIVER":
        "offscreen"}: the whole environment replaced, so LD_LIBRARY_PATH (a
        cluster module's libraries, a local libEGL) is gone and Luanti can't
        find EGL ("Could not create window and context!" in the run
        directory's stderr.txt, then a socket timeout here). Pass this
        process's environment on, plus that variable.
      - the subprocess runs in its own session, so it outlives a crash of
        this process: close the env at exit (which also deletes its run
        directory, luanti-run-* in the working directory).
      - Luanti leaks about one frame per step (measured 2026-12-03: +0.15 GB
        per 1000 steps at 224 px, steadily; less at 64 px). A 500k-step run
        with its evaluations would need over 100 GB (an OOM kill on the
        cluster at 64 GB). At a reset, once Luanti holds more than
        MAX_LUANTI_GB, stop it: Craftium then starts a fresh one (a few
        seconds), seeded by that reset's seed. Envs with soft resets (Room,
        SmallRoom) then start from the initial heading instead of carrying
        the last episode's over."""

    MAX_LUANTI_GB = 3.0

    def __init__(self, env):
        super().__init__(env)
        mt = env.unwrapped.mt
        if mt.proc_env is not None:
            mt.proc_env = {**os.environ, **mt.proc_env}
        self.restarts = 0
        import atexit
        atexit.register(self.close)

    def _luanti_gb(self) -> float:
        proc = self.env.unwrapped.mt.proc
        if proc is None or proc.poll() is not None:
            return 0.0
        try:
            import psutil
            return psutil.Process(proc.pid).memory_info().rss / 2**30
        except Exception:                                        # no psutil, or the process just exited
            return 0.0

    def reset(self, **kwargs):
        u = self.env.unwrapped
        if u.mt_chann.is_open() and self._luanti_gb() > self.MAX_LUANTI_GB:
            u.mt_chann.send_kill()                               # as CraftiumEnv.reset does for a hard reset
            u.mt_chann.close_conn()                              # closed channel: the reset starts a new Luanti
            u.mt.close_pipes()
            u.mt.wait_close()
            self.restarts += 1
        return self.env.reset(**kwargs)


class _MetaWorldAdapter(gym.Wrapper):
    """Two fixes for Meta-World (3.0.0):
      - it ignores reset's seed (its envs are seeded with an old-style seed()
        method), and its RandomTaskSelectWrapper draws the next task -- the
        object/goal layout -- from that unseeded generator, so reset(seed=s)
        doesn't determine the layout. A seeded reset here calls seed(s) first:
        the same seed gives the same layout, as fixed evaluation seeds need.
        Unseeded resets (training) are unchanged.
      - MT1 records episode statistics itself (info["episode"]), which collides
        with make_env's RecordEpisodeStatistics; its entry is dropped, so
        episodes are recorded once, like every other env's (after action
        repeat)."""

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.env.unwrapped.seed(int(seed))
        return self.env.reset(options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if "episode" in info:
            info = {k: v for k, v in info.items() if k != "episode"}
        return obs, reward, terminated, truncated, info


class _OwnGLContext(gym.Wrapper):
    """Gymnasium's MujocoRenderer (Adroit, Meta-World, FrankaKitchen) makes its
    GL context current only when one env holds several viewers, and its
    OffScreenViewer.render never does. With a training and an evaluation env
    in one process, the context created last stays current and the other env
    renders through it -- wrong frames, without any error. Make this env's own
    context current before every render. Does nothing for envs without that
    renderer (dm_control makes its context current itself; Pendulum,
    BipedalWalker render without MuJoCo)."""

    def render(self):
        renderer = getattr(self.env.unwrapped, "mujoco_renderer", None)
        viewer = renderer._viewers.get("rgb_array") if renderer is not None else None
        if viewer is not None:
            viewer.make_context_current()
        return self.env.render()


# Adroit door/hammer/relocate, dense reward: gymnasium-robotics 1.2.1 flipped
# the sign of the "take the hand to the object" term, +0.1 * |palm - target|
# instead of DAPG's -0.1 (a refactor bug: it rewards moving the hand away;
# Gymnasium-Robotics PR #220, fixed on main in May 2026, in no release up to
# 1.4.2). Positions as the env's own step() reads them.
_ADROIT_REACH_TERM = {
    "AdroitHandDoor": ("site", "handle_site_id", "grasp_site_id"),
    "AdroitHandHammer": ("body", "obj_body_id", "S_grasp_site_id"),
    "AdroitHandRelocate": ("body", "obj_body_id", "S_grasp_site_id"),
}


def _adroit_reward_is_buggy() -> bool:
    from packaging.version import Version
    import gymnasium_robotics
    return Version("1.2.1") <= Version(gymnasium_robotics.__version__) <= Version("1.4.2")


class _AdroitRewardFix(gym.Wrapper):
    """Restores DAPG's sign on the reach term of Adroit's dense reward:
    reward - 0.2 * |palm - target| turns +0.1 * d into -0.1 * d. Applied per
    simulator step (before action repeat)."""

    def __init__(self, env, target_kind, target_attr, palm_attr):
        super().__init__(env)
        self._kind, self._target_attr, self._palm_attr = target_kind, target_attr, palm_attr

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        u = self.env.unwrapped
        target_id = getattr(u, self._target_attr)
        target = u.data.site_xpos[target_id] if self._kind == "site" else u.data.xpos[target_id]
        palm = u.data.site_xpos[getattr(u, self._palm_attr)]
        return obs, reward - 0.2 * float(np.linalg.norm(palm - target)), terminated, truncated, info


# Navigation tasks that end only at their goal, so ending is success
# (_GoalSuccess). The rest of ViZDoom's and Craftium's tasks end on death too,
# or don't end at all: no success metric.
_GOAL_ONLY_VIZDOOM = ("VizdoomMyWayHome",)
_GOAL_ONLY_CRAFTIUM = ("Craftium/Room", "Craftium/SmallRoom")


def _make(env_id: str, **kwargs):
    env = gym.make(env_id, **kwargs)
    if "Meta-World" in env_id:
        return _MetaWorldAdapter(env)
    if env_id.startswith("MiniWorld"):
        return _GoalSuccess(env)
    if env_id.startswith("Vizdoom"):
        env = _VizDoomAdapter(env)
        return _GoalSuccess(env) if env_id.startswith(_GOAL_ONLY_VIZDOOM) else env
    if env_id.startswith("Craftium"):
        env = _CraftiumAdapter(env)
        return _GoalSuccess(env, any_reward=True) if env_id.startswith(_GOAL_ONLY_CRAFTIUM) else env
    task = env_id.split("-")[0].replace("Dense", "")
    if task in _ADROIT_REACH_TERM and not getattr(env.unwrapped, "sparse_reward", False) \
            and _adroit_reward_is_buggy():
        env = _AdroitRewardFix(env, *_ADROIT_REACH_TERM[task])
    return env


def _wrap(env, wrappers):
    """cfg.env.wrappers: observation wrappers by import path, applied right
    after gym.make (e.g. gym_gridworlds' MatrixWithGoalWrapper, so a state
    observation includes FourRooms' random goal)."""
    import importlib
    for path in wrappers or ():
        module, name = str(path).rsplit(".", 1)
        env = getattr(importlib.import_module(module), name)(env)
    return env


def _make_dmc(env_id: str, image_size: int, action_repeat: int = 1, wrappers=(), camera_id=0, **env_kwargs):
    """camera_id (cfg.env.camera_id): the dm_control camera the frames come
    from, by index or name (cheetah and walker: 0 = "side", 1 = "back"; -1
    is the free camera)."""
    from gymnasium.wrappers import AddRenderObservation

    _register_env_ids(env_id)
    env = _wrap(gym.make(
        env_id,
        render_mode="rgb_array",
        render_kwargs=dict(height=image_size, width=image_size, camera_id=camera_id),
        **env_kwargs,
    ), wrappers)
    return AddRenderObservation(_repeat(env, action_repeat), render_only=True)


def _make_carracing(env_id: str, image_size: int, action_repeat: int = 1, wrappers=(), **env_kwargs):
    return _repeat(_wrap(_make(env_id, render_mode="rgb_array", **env_kwargs), wrappers), action_repeat)


def _make_gym(env_id: str, image_size: int, action_repeat: int = 1, wrappers=(), **env_kwargs):
    """Generic pixel builder for envs that don't natively emit pixel
    observations and don't support dm_control's render_kwargs convention
    (Adroit hand envs, FrankaKitchen, Pendulum, BipedalWalker, FourRooms):
    render_mode="rgb_array" + swap the observation for the rendered frame via
    AddRenderObservation, then resize down to image_size. Unlike dm_control,
    these envs don't expose a height/width render kwarg, so rendering itself
    always happens at the env's native camera resolution (480x480 for Adroit)
    -- ResizeObservation shrinks the frame post-render, before it reaches the
    replay buffer. Without this, finetune mode (raw pixels in the buffer)
    stores every frame at native resolution regardless of image_size, which
    is both wasted memory (EmbeddingNet resizes to the encoder's input size
    anyway) and, at buffer_size=1_000_000, enough to OOM (480x480x3 x 1M
    = 691 GB). Frames that aren't square (BipedalWalker's 600x400) are
    squashed: the encoders' center crop would otherwise cut off the walker,
    which sits left of center.
    """
    from gymnasium.wrappers import AddRenderObservation, ResizeObservation

    _register_env_ids(env_id)
    env = _repeat(_wrap(_make(env_id, render_mode="rgb_array", **env_kwargs), wrappers), action_repeat)
    env = AddRenderObservation(_OwnGLContext(env), render_only=True)
    return ResizeObservation(env, (image_size, image_size))


def _make_frames(env_id: str, image_size: int, action_repeat: int = 1, wrappers=(), **env_kwargs):
    """Envs whose observations already are camera frames: the first-person
    navigation envs (MiniWorld, ViZDoom, Craftium). Craftium renders at
    image_size directly, MiniWorld 4:3 at image_size high (obs_width/
    obs_height; env.kwargs can override them), ViZDoom at its scenario's
    screen_resolution (320x240 for the bundled scenarios;
    env.kwargs.screen_resolution, e.g. RES_640X480). Frames that aren't
    image_size square are resized to it -- squashed, as BipedalWalker's, not
    cropped. Their own frame skips (ViZDoom frame_skip,
    Craftium frameskip; env.kwargs) skip rendering the frames in between,
    which algo.action_repeat doesn't."""
    from gymnasium.wrappers import ResizeObservation

    _register_env_ids(env_id)
    if env_id.startswith("MiniWorld"):
        # MiniWorld fixes the vertical field of view (60 degrees) and derives
        # the horizontal one from the frame's aspect ratio: a square frame
        # would show 60 degrees across instead of the ~75 of its native 4:3
        # (80x60). Render 4:3 and squash, as ViZDoom's 4:3 frames are.
        env_kwargs = {"obs_width": image_size * 4 // 3, "obs_height": image_size, **env_kwargs}
    elif env_id.startswith("Craftium"):
        # Square, as Craftium's own tasks (64x64).
        env_kwargs = {"obs_width": image_size, "obs_height": image_size, **env_kwargs}
    env = _repeat(_wrap(_make(env_id, **env_kwargs), wrappers), action_repeat)
    if env.observation_space.shape[:2] != (image_size, image_size):
        env = ResizeObservation(env, (image_size, image_size))
    return env


def _make_state(env_id: str, image_size: int, action_repeat: int = 1, wrappers=(), **env_kwargs):
    _register_env_ids(env_id)
    # FlattenObservation: dm_control/FrankaKitchen/etc emit Dict observations
    # (separate proprioceptive components) natively -- ReplayBuffer needs a
    # flat obs_shape, and a Dict space has no .shape at all. Box-observation
    # envs (e.g. Pendulum-v1) pass through this wrapper as a no-op.
    env = _make(env_id, **env_kwargs)
    if env_id.startswith("MiniWorld"):                    # frames natively: state read from the simulator
        env = _MiniWorldState(env)
    elif env_id.startswith("Vizdoom"):
        env = _VizDoomState(env)
    elif env_id.startswith("Craftium"):
        raise ValueError("Craftium has no state observations (frames only): use craftium_pixels.yaml")
    return gym.wrappers.FlattenObservation(_repeat(_wrap(env, wrappers), action_repeat))


ENV_BUILDERS = {
    "dmc": _make_dmc,
    "carracing": _make_carracing,
    "gym": _make_gym,
    "frames": _make_frames,
    "state": _make_state,
}


class _StackToChannels(gym.ObservationWrapper):
    """
    gymnasium.wrappers.FrameStackObservation stacks along a NEW leading
    axis -- (num_stack, H, W, C), verified against Farama's docs -- not
    concatenated into the channel axis. Every pixel builder in this file
    (and FrozenEncoderWrapper/the raw-pixel buffer path) expects a plain
    (H, W, C) frame, so this merges the stack axis into the channel axis
    right after stacking: (N, H, W, C) -> (H, W, N*C). Everything
    downstream then sees a wider-than-usual but otherwise ordinary frame.
    """

    def __init__(self, env, num_stack: int):
        super().__init__(env)
        n, h, w, c = env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(h, w, n * c), dtype=env.observation_space.dtype
        )

    def observation(self, obs):
        n, h, w, c = obs.shape
        return np.asarray(obs).transpose(1, 2, 0, 3).reshape(h, w, n * c)


def env_kwargs(cfg) -> dict:
    """cfg.env.kwargs: extra arguments for gym.make (e.g. FourRooms' random_goals)."""
    from omegaconf import OmegaConf
    kw = cfg.env.get("kwargs")
    return OmegaConf.to_container(kw, resolve=True) if OmegaConf.is_config(kw) else dict(kw or {})


def make_env(cfg: DictConfig, embedding_net=None, wrap_encoder: bool = True):
    """
    wrap_encoder=True  -> frozen fast path: env emits feature vectors.
    wrap_encoder=False -> finetune path: env emits raw uint8 HWC pixels;
                          encoding happens inside the training loop.

    frame_stack (cfg.embedding.get("frame_stack", 1)): stacks N consecutive
    frames into the channel axis, (H, W, 3N), before anything else sees
    them. How the encoder uses the stack is its own business
    (embedding.frame_fusion, see EmbeddingNet): `random` can take it as one
    wide input; pretrained backbones encode each frame and fuse the outputs.
    """
    if cfg.env.id.startswith("Craftium") and not cfg.env.get("allow_wallclock_dynamics", False):
        raise ValueError(
            "Craftium's movement per action depends on wall-clock frame time (Luanti has no fixed "
            "time step): results change with encoder speed and hardware, and within a run between "
            "fast (warm-up, evaluation) and slow (training) steps. See docs/RUNNING_EXPERIMENTS.md "
            "(Environments, craftium_pixels.yaml); env.allow_wallclock_dynamics=true runs it anyway.")
    # Builder options outside env.kwargs: the camera of a dm_control env
    # (env.camera_id; 0 when the config has none, as before the option existed).
    builder_kw = {"camera_id": cfg.env.get("camera_id", 0)} if cfg.env.builder == "dmc" else {}
    env = ENV_BUILDERS[cfg.env.builder](
        cfg.env.id, cfg.env.get("image_size", 84),
        action_repeat=int(cfg.algo.get("action_repeat", 1)),
        wrappers=list(cfg.env.get("wrappers") or ()),
        **builder_kw,
        **env_kwargs(cfg),
    )
    if cfg.env.get("rotate_180", False):
        # Cameras mounted upside down (Meta-World's corner cameras: their up
        # axis points down) render frames rotated 180 degrees. Undoing that
        # takes a rotation: a vertical flip alone leaves them mirrored.
        env = gym.wrappers.TransformObservation(
            env, lambda o: np.ascontiguousarray(o[::-1, ::-1]), env.observation_space)
    frame_stack = cfg.embedding.get("frame_stack", 1) if cfg.env.builder != "state" else 1
    if frame_stack > 1 and cfg.embedding.get("name") is not None:
        env = gym.wrappers.FrameStackObservation(env, frame_stack)
        env = _StackToChannels(env, frame_stack)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    if embedding_net is not None and wrap_encoder:
        env = FrozenEncoderWrapper(env, embedding_net, amp_bf16=cfg.perf.amp_bf16)
    return env


# ------------------------------------------------------------------------------
# Networks (CleanRL SAC, plus input LayerNorm for large-scale PVR features)
# ------------------------------------------------------------------------------


class SoftQNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: list, obs_norm: bool = True):
        super().__init__()
        # Input LayerNorm is for high-dim PVR features only. On a low-dim
        # state vector, per-sample normalization aliases states (LN(x) is
        # invariant to x -> a*x + b*1) and couples every dim through noisy
        # 17-sample statistics -- pass obs_norm=False there.
        self.obs_norm = nn.LayerNorm(obs_dim) if obs_norm else nn.Identity()
        self.fc1 = nn.Linear(obs_dim + action_dim, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.fc3 = nn.Linear(hidden[1], 1)

    def forward(self, obs, action):
        x = torch.cat([self.obs_norm(obs), action], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: list, action_space, obs_norm: bool = True):
        super().__init__()
        # See SoftQNetwork: LayerNorm for PVR features, Identity for state.
        self.obs_norm = nn.LayerNorm(obs_dim) if obs_norm else nn.Identity()
        self.fc1 = nn.Linear(obs_dim, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.fc_mean = nn.Linear(hidden[1], action_dim)
        self.fc_logstd = nn.Linear(hidden[1], action_dim)
        self.register_buffer(
            "action_scale",
            torch.tensor(
                (action_space.high - action_space.low) / 2.0, dtype=torch.float32
            ),
        )
        self.register_buffer(
            "action_bias",
            torch.tensor(
                (action_space.high + action_space.low) / 2.0, dtype=torch.float32
            ),
        )

    def forward(self, x):
        x = self.obs_norm(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mean = self.fc_mean(x)
        log_std = torch.tanh(self.fc_logstd(x))
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)
        return mean, log_std

    def get_action(self, x):
        mean, log_std = self(x)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # reparameterization trick
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        log_prob = log_prob - torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean_action = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean_action


# ------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------


def _success_fn_for(env_id: str):
    """Per-episode success extractor for envs with a meaningful task-
    completion signal in info, or None for envs without one (return is the
    only universal metric). Dispatches on env_id substring, same convention
    as _make_dmc/_make_state/gym_wrappers.py.

    Takes the list of info dicts collected across one episode's steps,
    returns a single 0..1 success value for that episode.
    """
    if "Adroit" in env_id:
        # info["success"] is a per-step boolean (D4RL convention) -- treat
        # the episode as successful if it was ever True at any point, not
        # just at the final step (matches train_bc.py::evaluate()'s
        # max(ep_success, ...) convention for the same envs).
        return lambda infos: float(any(i.get("success", False) for i in infos))
    if "Meta-World" in env_id:
        # info["success"] is per step (float 0/1); an episode succeeds if the
        # task was ever completed, Meta-World's own evaluation convention.
        return lambda infos: float(any(i.get("success", 0.0) > 0 for i in infos))
    if env_id.startswith(("HandManipulate", "HandReach")):
        # Shadow Dexterous Hand: info["is_success"] per step (goal within
        # tolerance). These tasks never end early, so success is judged at the
        # last step -- the hand still holds the goal when time runs out -- as
        # in the papers reporting them, not at any step.
        return lambda infos: float(infos[-1].get("is_success", 0.0) > 0)
    if env_id.startswith(("MiniWorld",) + _GOAL_ONLY_VIZDOOM + _GOAL_ONLY_CRAFTIUM):
        # info["success"] from _GoalSuccess: the goal was reached.
        return lambda infos: float(any(i.get("success", False) for i in infos))
    if "FrankaKitchen" in env_id:
        # No boolean success field at all -- FrankaKitchen is a composite
        # multi-subtask env. info carries tasks_to_complete (remaining) and
        # episode_task_completions (done so far), both lists. Total subtask
        # count = remaining + done, read at the first step (before anything
        # completes); fraction complete = done at the last step / total.
        def _franka_success(infos):
            total = len(infos[0]["tasks_to_complete"]) + len(infos[0]["episode_task_completions"])
            if total == 0:
                return 0.0
            return len(infos[-1]["episode_task_completions"]) / total

        return _franka_success
    return None


def evaluate(act_fn, env, n_episodes: int, device, encode_fn=None, success_fn=None, seeds=None) -> dict:
    """act_fn: (1, feat_dim) tensor -> (1, action_dim) deterministic action
    (SAC: the mean action; DrQ-v2: the policy mean).
    encode_fn: obs -> feature tensor (pixel path, where the env emits
    pixels); None when the env already emits features/state vectors.
    success_fn: see _success_fn_for(); None means no success-rate tracking
    (that key is omitted from the returned dict entirely).
    seeds: one reset seed per episode, to evaluate on fixed episodes; None
    continues the env's own random stream."""
    if seeds is not None and len(seeds) != n_episodes:
        raise ValueError(f"evaluate: {len(seeds)} seeds for {n_episodes} episodes")
    returns = []
    successes = [] if success_fn is not None else None
    for i in range(n_episodes):
        obs, _ = env.reset(seed=None if seeds is None else seeds[i])
        ep_return, done = 0.0, False
        ep_infos = [] if success_fn is not None else None
        while not done:
            if encode_fn is not None:
                obs_t = encode_fn(obs)
            else:
                obs_t = torch.as_tensor(
                    obs, dtype=torch.float32, device=device
                ).unsqueeze(0)
            with torch.no_grad():
                action = act_fn(obs_t)
            action = action.squeeze(0).cpu().numpy()
            # A discrete action comes out 0-d: pass a plain int (gym_gridworlds
            # looks actions up in a dict, which an ndarray can't key).
            obs, reward, term, trunc, info = env.step(action.item() if action.ndim == 0 else action)
            ep_return += float(reward)
            if ep_infos is not None:
                ep_infos.append(info)
            done = term or trunc
        returns.append(ep_return)
        if successes is not None:
            successes.append(success_fn(ep_infos))
    stats = {
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
    }
    if successes is not None:
        stats["success_rate"] = float(np.mean(successes))
    return stats
