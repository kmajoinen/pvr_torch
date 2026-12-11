"""
Continuing RL runs across jobs, chunked runs, and the early-discard gate
(train_sac.py, train_xqc.py, train_drqv2.py, train_discrete.py).

A run lives in its run directory (hydra.run.dir). With resume.enabled (the
default), a job that finds <run dir>/checkpoint.pt continues from it; a run
dir must therefore stay the same across a run's jobs (no job id or time in
it).

What a checkpoint restores
  networks, target networks, optimizers, temperature, reward normaliser,
  the encoder and its optimizer when it trains, counters, every RNG
  (python, numpy, torch, CUDA, the trainers' own generators, the action
  space's), the W&B run id (the run continues in the same W&B run), the
  evaluation history and the gate's verdict.

The replay buffer (resume.buffer)
  Training episodes always reset with per-episode seeds (episode_seed), and
  every step's env action, buffer action, reward and end flags go to a
  transition log (replay_log.npz, tens of MB), saved at every stop.
  replay  A resumed job rebuilds the buffer by replaying the logged actions
          through a fresh env -- from the first episode needed to cover the
          buffer's last `capacity` slots -- and checks every reward and end
          flag against the log: a mismatch means the env doesn't reproduce
          (another CPU architecture, a nondeterministic env) and stops the
          job instead of training on a wrong buffer. It also leaves the env
          exactly where the last job stopped, mid-episode if need be. Costs
          stepping, rendering and encoding the replayed steps (no updates),
          and every resume replays back to the buffer's start. Observations
          re-rendered or re-encoded on other GPU hardware can differ in the
          last bits; rewards and states can't.
  saved   The buffer itself is written at every stop (replay_buffer_<step>/,
          the valid slots only, compressed if the buffer is) and read back.
          The interrupted episode is cut: its last transition, whose next
          observation was never stored, is dropped (the slot becomes the
          previous transition's final observation, a time-limit end), the
          log marks the cut (restart), and the env starts the next episode
          (run.cut_episode tells the trainer to reset per-episode state).
          The old copy is deleted before the new one is written, so a run
          holds one copy at most; a write that fails (disk full, quota)
          leaves a log-only checkpoint, and the next job replays instead.
  auto    (default) saved for feature and state buffers -- small (1M x 2048
          float32 = 8 GB), and replaying them costs about as much as the
          training steps did, since rendering and encoding dominate there --
          and replay for pixel buffers, which are large and whose replay only
          renders (updates dominate a pixel run).
  A discarded run's saved buffer is deleted; continuing it later rebuilds the
  buffer from the log (which records the cuts, so a run can switch modes).

Stopping and continuing
  resume.chunk   steps (or a fraction of algo.total_timesteps) per job: the
                 job saves and stops ("paused") after that many steps, and
                 the same command continues the run in the next job.
  resume.every   steps: also checkpoint every N steps without stopping
                 (protects against crashes and hard kills; null: off).
  signals        SIGUSR1 or SIGTERM: save at the next step and stop
                 ("preempted"; the flag is process-wide, so a hydra -m sweep
                 starts nothing more after it). On Slurm, ask for the signal
                 ahead of the time limit, since the time-limit SIGTERM is
                 followed by SIGKILL after KillWait (often 30 s): with srun,
                 #SBATCH --signal=USR1@600 reaches the step's python
                 directly; python started in the background of the batch
                 script needs --signal=B:USR1@600 and a trap that forwards it
                 (see docs/RUNNING_EXPERIMENTS.md).
  one job per run  A job that finds the run marked running by another Slurm
                 job still in the queue (squeue) exits without touching it.

The gate (gate.*)
  At the first evaluation at or after gate.at (steps or a fraction), the mean
  of the last gate.window evaluations' gate.metric (return | success) is
  compared with gate.threshold: the verdict (pass/fail, or only the value if
  no threshold) goes to run_status.json and W&B (gate/*). gate.action=stop
  also stops a failing run ("discarded", with a checkpoint, so it can still
  be continued: set gate.action=record and resubmit). gate.action=record
  never stops. The verdict is taken once per run.

run_status.json (next to the checkpoint) says where a run is: running,
paused, preempted, discarded or finished, with its step and the gate's
verdict. Scripts read it with

    python -m src.rl.resume state <run dir>        # one word: new, running, paused, ...
    python -m src.rl.resume summary <dir>           # a table of every run below <dir>

A job started on a finished run, or on a discarded run whose gate still
says stop, exits at once without training.
"""

import json
import os
import random
import shutil
import signal
import sys
import time
from typing import Optional

import numpy as np
import torch

CHECKPOINT = "checkpoint.pt"
STATUS = "run_status.json"
LOG = "replay_log.npz"

# Settings a resumed job may change; everything else must match the run's
# first job (a different env, encoder or schedule would make it another run).
_MAY_CHANGE = ("resume", "gate", "timing", "wandb", "save", "device", "perf")


_SIGNAL = [None]          # process-wide: a signal stops this run and every later one in the process
SQUEUE_ALIVE = ["squeue", "-h", "--states=PENDING,RUNNING,SUSPENDED,COMPLETING,CONFIGURING"]


def _job_alive(job_id: str) -> bool:
    """Whether Slurm may still be running the job. Fails closed inside a Slurm
    job: when squeue can't answer (a slurmctld timeout, squeue missing from a
    container) the job counts as alive, so this one exits -- a skipped run can
    simply be resubmitted, while two jobs on one run overwrite each other.
    Only "Invalid job id" (Slurm has forgotten the job) or an empty listing
    counts as gone. Outside Slurm (no SLURM_JOB_ID) an unreachable squeue
    means gone. The long --jobs= form (squeue's -j takes an optional,
    attached argument) and an explicit list of live states: a job that just
    ended -- crashed or finished, still in Slurm's memory for MinJobAge --
    isn't listed, so a dependency-chained resubmission right after it runs."""
    import subprocess
    try:
        p = subprocess.run(SQUEUE_ALIVE + [f"--jobs={job_id}"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return bool(os.environ.get("SLURM_JOB_ID"))
    if p.returncode == 0:
        return bool(p.stdout.strip())
    return "Invalid job id" not in p.stderr


def episode_seed(run_seed: int, episode: int) -> int:
    """The reset seed of a run's training episode `episode` (0, 1, ...).
    Independent of the evaluation seeds (src/rl/common.eval_episodes)."""
    return int(np.random.SeedSequence([int(run_seed), 2, int(episode)]).generate_state(1)[0])


def _steps(x, total: int) -> Optional[int]:
    """A step count, or a fraction (0 < x < 1) of `total`."""
    if x is None:
        return None
    x = float(x)
    if x <= 0:
        raise ValueError(f"expected a positive step count or fraction, got {x}")
    return max(1, int(round(x * total))) if x < 1 else int(x)


# ── state of objects ────────────────────────────────────────────────────────────


def _state_of(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    return obj.state_dict()


def _load_into(obj, state) -> None:
    if isinstance(obj, torch.Tensor):
        with torch.no_grad():
            obj.copy_(state.to(obj.device))
    else:
        obj.load_state_dict(state)


def rng_state(generators: dict) -> dict:
    out = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
           "generators": {k: g.get_state() for k, g in generators.items()}}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def set_rng_state(state: dict, generators: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    for k, g in generators.items():
        if k in state["generators"]:
            g.set_state(state["generators"][k])


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def config_changes(old: dict, new: dict) -> list:
    """Settings that differ between a run's first job and this one, outside
    the ones a resumed job may change."""
    a, b = _flatten(old), _flatten(new)
    return sorted(k for k in set(a) | set(b)
                  if k.split(".")[0] not in _MAY_CHANGE and a.get(k, "<unset>") != b.get(k, "<unset>"))


# ── the transition log ──────────────────────────────────────────────────────────


class TransitionLog:
    """Every training step's env action (exactly as passed to env.step), the
    action stored in the buffer, the reward and the end flags; `restart`
    marks a step after which a saved-buffer resume cut the episode (the env
    started the next one). Arrays sized for the whole run, allocated at the
    first record."""

    def __init__(self, total_steps: int):
        self.total = int(total_steps)
        self.n = 0
        self.env_action = self.buffer_action = None
        self.reward = np.zeros(self.total, dtype=np.float64)
        self.terminated = np.zeros(self.total, dtype=bool)
        self.truncated = np.zeros(self.total, dtype=bool)
        self.restart = np.zeros(self.total, dtype=bool)

    def ends(self, n: int) -> np.ndarray:
        """Steps (< n) after which an episode ended, by itself or cut."""
        return self.terminated[:n] | self.truncated[:n] | self.restart[:n]

    def record(self, env_action, buffer_action, reward, terminated, truncated) -> None:
        ea, ba = np.asarray(env_action), np.asarray(buffer_action, dtype=np.float32)
        if self.env_action is None:
            self.env_action = np.zeros((self.total, *ea.shape), dtype=ea.dtype)
            self.buffer_action = np.zeros((self.total, *ba.shape), dtype=np.float32)
        i = self.n
        self.env_action[i], self.buffer_action[i] = ea, ba
        self.reward[i], self.terminated[i], self.truncated[i] = float(reward), bool(terminated), bool(truncated)
        self.n += 1

    def save(self, path: str) -> None:
        n = self.n
        tmp = path + ".tmp.npz"
        np.savez(tmp, n=n, env_action=self.env_action[:n], buffer_action=self.buffer_action[:n],
                 reward=self.reward[:n], terminated=self.terminated[:n], truncated=self.truncated[:n],
                 restart=self.restart[:n])
        os.replace(tmp, path)

    def load(self, path: str, n: int) -> None:
        d = np.load(path)
        if int(d["n"]) < n:
            raise RuntimeError(f"{path} holds {int(d['n']):,} steps, the checkpoint needs {n:,}")
        ea, ba = d["env_action"][:n], d["buffer_action"][:n]
        self.env_action = np.zeros((self.total, *ea.shape[1:]), dtype=ea.dtype)
        self.buffer_action = np.zeros((self.total, *ba.shape[1:]), dtype=np.float32)
        self.env_action[:n], self.buffer_action[:n] = ea, ba
        self.reward[:n], self.terminated[:n], self.truncated[:n] = d["reward"][:n], d["terminated"][:n], d["truncated"][:n]
        if "restart" in d:
            self.restart[:n] = d["restart"][:n]
        self.n = n


def _env_action(a: np.ndarray):
    return a.item() if a.ndim == 0 else a


def rebuild_buffer(env, rb, log: TransitionLog, n: int, run_seed: int):
    """Replays the logged steps [s0, n) into `rb`, where s0 is the start of
    the latest episode from which at least rb.capacity steps remain (each
    step fills at least one slot, so the replayed slots cover the buffer's
    last `capacity` -- the buffer ends up holding exactly what it held), or
    step 0. Checks every reward and end flag against the log. A step marked
    `restart` (a saved-buffer resume cut the episode there) ends its episode
    like a time limit. Returns the observation to continue from and the next
    episode's number."""
    ends = np.flatnonzero(log.ends(n))
    starts = np.concatenate([[0], ends + 1])
    ep = int(np.flatnonzero(starts <= n - rb.capacity)[-1]) if n >= rb.capacity else 0
    s0 = int(starts[ep])
    t_start = time.time()
    print(f"Resume: rebuilding the replay buffer by replaying steps {s0:,}-{n:,} "
          f"(episodes {ep:,}-{len(ends):,}) ...", flush=True)
    obs, _ = env.reset(seed=episode_seed(run_seed, ep))
    report = max(1, (n - s0) // 10)
    for t in range(s0, n):
        next_obs, reward, terminated, truncated, _ = env.step(_env_action(log.env_action[t]))
        if (float(reward) != log.reward[t] or bool(terminated) != log.terminated[t]
                or bool(truncated) != log.truncated[t]):
            raise RuntimeError(
                f"Resume: replaying step {t:,} (episode {ep:,}) gave reward {float(reward)!r}, terminated "
                f"{bool(terminated)}, truncated {bool(truncated)}; the log says {log.reward[t]!r}, "
                f"{bool(log.terminated[t])}, {bool(log.truncated[t])}. The env doesn't reproduce here (another "
                "CPU architecture or library version than the run's first job, or a nondeterministic env), so "
                "the buffer can't be rebuilt: continue the run where it started, or use resume.buffer=saved.")
        cut = bool(log.restart[t])
        rb.add(obs, next_obs, log.buffer_action[t], reward, terminated, truncated or cut)
        if terminated or truncated or cut:
            ep += 1
            obs, _ = env.reset(seed=episode_seed(run_seed, ep))
        else:
            obs = next_obs
        if (t - s0 + 1) % report == 0:
            print(f"  replayed {t - s0 + 1:,}/{n - s0:,} steps ({time.time() - t_start:.0f} s)", flush=True)
    print(f"Resume: buffer rebuilt in {time.time() - t_start:.0f} s ({len(rb):,} slots)", flush=True)
    return obs, ep


# ── the run's control ───────────────────────────────────────────────────────────


def read_status(run_dir: str) -> dict:
    try:
        with open(os.path.join(run_dir, STATUS)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


class RunControl:
    """One per training run; see the module docstring. Typical use:

        run = RunControl(cfg, save_dir, total_steps)     # first thing in main()
        if run.skip: return
        wandb = init_wandb(..., run_id=run.wandb_id)     # same W&B run when resuming
        ...build networks, optimizers, the buffer...
        objects = {"actor": actor, "critic_opt": critic_optimizer, ...}
        extra = run.restore(objects)                      # counters saved last time ({} for a new run)
        obs = run.start(env, rb, generators={...})        # reset, or rebuild buffer + env state
        for step in range(run.start_step + 1, total + 1):
            if run.should_stop(step - 1):
                run.save(step - 1, objects, {...counters}, rb); break
            ... act ...;  run.record(env_action, buffer_action, reward, terminated, truncated)
            if terminated or truncated: obs = run.reset(env)
            ... after an evaluation: run.evaluated(step, stats, wandb)
        else:
            run.finish(total)
    """

    def __init__(self, cfg, run_dir: str, total_steps: int):
        from omegaconf import OmegaConf
        self.cfg, self.dir, self.total = cfg, run_dir, int(total_steps)
        self.config = OmegaConf.to_container(cfg, resolve=True)
        r = cfg.get("resume") or {}
        g = cfg.get("gate") or {}
        self.enabled = bool(r.get("enabled", True))
        self.buffer_mode = str(r.get("buffer", "auto"))        # auto: resolved in start()
        if self.buffer_mode not in ("auto", "replay", "saved"):
            raise ValueError(f"resume.buffer={self.buffer_mode!r}; expected auto, replay or saved")
        self.chunk = _steps(r.get("chunk"), self.total)
        self.every = _steps(r.get("every"), self.total)
        self.gate_at = _steps(g.get("at"), self.total)
        self.gate_metric = str(g.get("metric", "return"))
        if self.gate_metric not in ("return", "success"):
            raise ValueError(f"gate.metric={self.gate_metric!r}; expected return or success")
        self.gate_threshold = None if g.get("threshold") is None else float(g["threshold"])
        self.gate_window = max(1, int(g.get("window", 1)))
        self.gate_action = str(g.get("action", "record"))
        if self.gate_action not in ("record", "stop"):
            raise ValueError(f"gate.action={self.gate_action!r}; expected record or stop")
        if self.gate_action == "stop" and self.gate_threshold is None:
            raise ValueError("gate.action=stop needs gate.threshold")

        self.seed = int(cfg.seed)
        self.cut_episode = False      # start() cut the interrupted episode (saved buffer): reset per-episode state
        self.log = TransitionLog(self.total)
        self.episode = 0
        self.start_step = 0
        self.evals, self.gate_result = [], None
        self.ckpt, self.skip, self.wandb_id = None, None, None
        self._stop_reason, self._last_save = None, 0

        path = os.path.join(run_dir, CHECKPOINT)
        status = read_status(run_dir)
        if _SIGNAL[0] is not None:
            print("Resume: this process was signalled to stop; not starting another run")
            self.skip = "signalled"
            return
        other, me = status.get("job_id"), os.environ.get("SLURM_JOB_ID")
        if (self.enabled and status.get("state") == "running" and other and other != me
                and _job_alive(other)):
            print(f"Resume: {run_dir} is being run by Slurm job {other}, which is still in the queue; "
                  "not starting a second job on it.")
            self.skip = "running elsewhere"
            return
        if self.enabled and status.get("state") == "finished":
            print(f"Resume: {run_dir} finished at step {status.get('step'):,}; nothing to do.")
            self.skip = "finished"
            return
        if self.enabled and os.path.isfile(path):
            self.ckpt = torch.load(path, map_location="cpu", weights_only=False)
            changed = config_changes(self.ckpt["config"], self.config)
            if changed:
                raise ValueError(
                    f"Resume: {run_dir}'s first job ran with other settings for {', '.join(changed)}. A resumed "
                    "job may only change resume.*, gate.*, timing.*, wandb.*, save.*, device and perf.*: start "
                    "a new run (another hydra.run.dir) for other settings")
            self.start_step = int(self.ckpt["step"])
            self.wandb_id = self.ckpt.get("wandb_id")
            self.evals = list(self.ckpt.get("evals", []))
            self.gate_result = self.ckpt.get("gate")
            g = self.gate_result
            if status.get("state") == "discarded" and self.gate_action == "stop" and g and g.get("passed") is False:
                print(f"Resume: {run_dir} was discarded at step {g['step']:,} ({self.gate_metric} {g['value']:.3g} "
                      f"< {g['threshold']:.3g}); set gate.action=record to continue it anyway.")
                self.skip = "discarded"
                return
            print(f"Resume: continuing {run_dir} from step {self.start_step:,} of {self.total:,}")
        self.chunk_end = min(self.total, self.start_step + self.chunk) if self.chunk else None
        if self.enabled:
            for sig in (signal.SIGUSR1, signal.SIGTERM):
                signal.signal(sig, self._on_signal)
        self._write_status("running", self.start_step)

    # ---- restoring -----------------------------------------------------------------

    def restore(self, objects: dict) -> dict:
        """Loads the checkpoint's state into `objects` (None entries skipped);
        returns the counters the trainer saved ({} for a new run)."""
        if self.ckpt is None:
            return {}
        saved = self.ckpt["objects"]
        for k, obj in objects.items():
            if obj is None:
                continue
            if k not in saved:
                raise KeyError(f"Resume: the checkpoint has no state for {k!r}")
            _load_into(obj, saved[k])
        return dict(self.ckpt.get("extra", {}))

    def start(self, env, rb, generators: Optional[dict] = None):
        """A new run: the first training reset. A resumed one: the buffer back
        (loaded, or rebuilt from the log), the env where the last job left it
        (replay) or at the next episode (saved), and every RNG as it was.
        Returns the observation to act on."""
        self.generators = {**getattr(self, "generators", {}), **(generators or {})}
        self.action_space = env.action_space
        if self.buffer_mode == "auto":
            pixels = np.dtype(rb.obs_dtype) == np.uint8
            self.buffer_mode = "replay" if pixels else "saved"
            print(f"Resume: buffer mode {self.buffer_mode} (auto: {'pixel' if pixels else 'feature/state'} buffer)")
        self._write_status("running", self.start_step)
        if self.ckpt is None:
            obs, _ = env.reset(seed=episode_seed(self.seed, 0))
            return obs
        n = self.start_step
        self.log.load(os.path.join(self.dir, LOG), n)
        bdir = self.ckpt.get("buffer_dir")
        if bdir and os.path.isdir(os.path.join(self.dir, bdir)):
            t = time.time()
            rb.load(os.path.join(self.dir, bdir))
            print(f"Resume: buffer loaded in {time.time() - t:.0f} s ({len(rb):,} slots)")
            if n and not self.log.ends(n)[n - 1]:
                # Stopped mid-episode: the episode is cut here (the env can't
                # be put back without a replay). Its last transition's next
                # observation was never stored, so it's dropped; the log
                # marks the cut, so a later replay ends the episode here too.
                rb.end_episode_at_last_slot()
                self.log.restart[n - 1] = True
                self.episode = int(self.ckpt["episode"]) + 1
                self.cut_episode = True
                print(f"Resume: the episode interrupted at step {n:,} is cut; the next one starts")
            else:
                self.episode = int(self.ckpt["episode"])     # the episode the last job had just reset to
            obs, _ = env.reset(seed=episode_seed(self.seed, self.episode))
        else:
            obs, self.episode = rebuild_buffer(env, rb, self.log, n, self.seed)
        set_rng_state(self.ckpt["rng"], self.generators)
        if self.ckpt.get("action_space") is not None:
            env.action_space.np_random.bit_generator.state = self.ckpt["action_space"]
        return obs

    def track_generator(self, name: str, generator: torch.Generator) -> None:
        """A torch.Generator made after start(): saved with the checkpoint, and
        restored now when resuming."""
        self.generators = {**getattr(self, "generators", {}), name: generator}
        if self.ckpt is not None and name in self.ckpt["rng"]["generators"]:
            generator.set_state(self.ckpt["rng"]["generators"][name])

    # ---- during training -----------------------------------------------------------

    def record(self, env_action, buffer_action, reward, terminated, truncated) -> None:
        self.log.record(env_action, buffer_action, reward, terminated, truncated)

    def reset(self, env):
        self.episode += 1
        obs, _ = env.reset(seed=episode_seed(self.seed, self.episode))
        return obs

    def evaluated(self, step: int, stats: dict, wandb=None) -> None:
        """Records an evaluation; takes the gate's verdict when it's due."""
        key = "return_mean" if self.gate_metric == "return" else "success_rate"
        if key not in stats:
            if self.gate_at is not None and self.gate_metric == "success":
                raise ValueError("gate.metric=success, but this env reports no success rate")
            return
        self.evals.append((int(step), float(stats[key])))
        if self.gate_at is None or self.gate_result is not None or step < self.gate_at:
            return
        vals = [v for _, v in self.evals[-self.gate_window:]]
        value = float(np.mean(vals))
        passed = None if self.gate_threshold is None else bool(value >= self.gate_threshold)
        self.gate_result = {"step": int(step), "metric": self.gate_metric, "value": value,
                            "window": len(vals), "threshold": self.gate_threshold, "passed": passed}
        verdict = ("no threshold: recorded only" if passed is None
                   else "pass" if passed else ("FAIL: stopping" if self.gate_action == "stop" else "FAIL (recorded only)"))
        print(f"  step {step:>8,}  GATE {self.gate_metric}={value:.3g} (mean of last {len(vals)} evals)"
              + (f" vs threshold {self.gate_threshold:.3g}" if self.gate_threshold is not None else "")
              + f": {verdict}", flush=True)
        if wandb is not None:
            log = {"gate/value": value}
            if passed is not None:
                log["gate/passed"] = float(passed)
            wandb.log(log, step=step)
        if passed is False and self.gate_action == "stop":
            self._stop_reason = "discarded"
        self._write_status("running", step)

    def should_stop(self, step: int) -> bool:
        """True when the job should save and stop after `step` steps: its
        chunk is done, a signal came, or the gate discarded the run. Also
        takes resume.every's periodic checkpoints (the caller's next save()
        call stops nothing then -- see save_due)."""
        if self._stop_reason is None:
            if _SIGNAL[0] is not None:
                self._stop_reason = "preempted"
            elif self.chunk_end is not None and step >= self.chunk_end and step < self.total:
                self._stop_reason = "paused"
        return self._stop_reason is not None

    def save_due(self, step: int) -> bool:
        """A periodic (resume.every) checkpoint is due after `step` steps."""
        return bool(self.enabled and self.every and step < self.total and step - self._last_save >= self.every
                    and step > self.start_step)

    def save(self, step: int, objects: dict, extra: dict, rb, wandb=None, stopping: bool = True) -> None:
        """Writes the checkpoint (and the buffer's log, or the buffer) for a
        continuation from step `step`."""
        if not self.enabled:
            print("resume.enabled=false: stopping without a checkpoint")
            self._write_status(self._stop_reason or "paused", step, checkpoint=False)
            return
        t = time.time()
        ckpt = {
            "step": int(step), "episode": self.episode,
            "objects": {k: _state_of(o) for k, o in objects.items() if o is not None},
            "extra": extra, "rng": rng_state(getattr(self, "generators", {})),
            "action_space": self.action_space.np_random.bit_generator.state if hasattr(self, "action_space") else None,
            "evals": self.evals, "gate": self.gate_result, "buffer_mode": self.buffer_mode,
            "wandb_id": wandb.run.id if wandb is not None and wandb.run is not None else self.wandb_id,
            "config": self.config,
        }
        if self.log.n != step:
            raise RuntimeError(f"Resume: the transition log has {self.log.n:,} steps at step {step:,}")
        self.log.save(os.path.join(self.dir, LOG))
        # At most one buffer copy on disk: the old one goes before the new one is
        # written (a run whose buffer is lost rebuilds it from the log). A
        # discarded run keeps none. A write that fails (disk full, quota)
        # leaves a log-only checkpoint, so the run still continues -- by replay.
        ckpt["buffer_dir"], written = None, ""
        for d in os.listdir(self.dir):
            if d.startswith("replay_buffer_"):
                shutil.rmtree(os.path.join(self.dir, d), ignore_errors=True)
        if self.buffer_mode == "saved" and not (stopping and self._stop_reason == "discarded"):
            name = f"replay_buffer_{step:09d}"
            path = os.path.join(self.dir, name)
            tb = time.time()
            try:
                rb.save(path)
                ckpt["buffer_dir"] = name
                gb = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path)) / 1e9
                written = f"; buffer {gb:.1f} GB in {time.time() - tb:.0f} s"
            except OSError as e:
                shutil.rmtree(path, ignore_errors=True)
                print(f"Resume: WARNING: couldn't write the buffer ({e}); this checkpoint keeps the log only, "
                      "so the next job rebuilds the buffer by replay", flush=True)
        tmp = os.path.join(self.dir, CHECKPOINT + ".tmp")
        torch.save(ckpt, tmp)
        os.replace(tmp, os.path.join(self.dir, CHECKPOINT))
        self._last_save = step
        state = (self._stop_reason or "paused") if stopping else "running"
        self._write_status(state, step)
        what = ("buffer saved" + written) if ckpt["buffer_dir"] else "log only: a resume rebuilds the buffer"
        print(f"Resume: checkpoint at step {step:,} ({state}; {what}); {time.time() - t:.0f} s in all", flush=True)

    def finish(self, step: int) -> None:
        """The run is complete: marks it finished, writes the log (the whole
        run's record, cuts included) and removes a saved buffer (the
        checkpoint and the log stay; they're small)."""
        if self.enabled and self.log.n:
            self.log.save(os.path.join(self.dir, LOG))
        for d in os.listdir(self.dir):
            if d.startswith("replay_buffer_"):
                shutil.rmtree(os.path.join(self.dir, d), ignore_errors=True)
        self._write_status("finished", step)

    # ---- internals -----------------------------------------------------------------

    def _on_signal(self, signum, frame):
        if _SIGNAL[0] is None:
            print(f"\nResume: got {signal.Signals(signum).name}: saving and stopping after this step", flush=True)
        _SIGNAL[0] = signum

    def _write_status(self, state: str, step: int, checkpoint: Optional[bool] = None) -> None:
        if checkpoint is None:
            checkpoint = os.path.isfile(os.path.join(self.dir, CHECKPOINT))
        status = {"state": state, "step": int(step), "total_steps": self.total, "checkpoint": checkpoint,
                  "buffer": self.buffer_mode, "gate": self.gate_result,
                  "job_id": os.environ.get("SLURM_JOB_ID"), "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        tmp = os.path.join(self.dir, STATUS + ".tmp")
        with open(tmp, "w") as f:
            json.dump(status, f, indent=1)
        os.replace(tmp, os.path.join(self.dir, STATUS))


# ── command line ────────────────────────────────────────────────────────────────


def _summary(root: str) -> None:
    rows = []
    for d, _, files in os.walk(root):
        if STATUS in files:
            s = read_status(d)
            g = s.get("gate") or {}
            gate = ("" if not g else f"{g.get('metric')}={g.get('value'):.3g}"
                    + ("" if g.get("passed") is None else (" pass" if g["passed"] else " FAIL")))
            rows.append((os.path.relpath(d, root), s.get("state", "?"), f"{s.get('step', 0):,}/{s.get('total_steps', 0):,}",
                         gate, s.get("updated", "")))
    if not rows:
        print(f"no runs with a {STATUS} below {root}")
        return
    rows.sort()
    w = [max(len(r[i]) for r in rows + [("run", "state", "step", "gate", "updated")]) for i in range(5)]
    for r in [("run", "state", "step", "gate", "updated")] + rows:
        print("  ".join(c.ljust(w[i]) for i, c in enumerate(r)))


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] not in ("state", "summary"):
        print("usage: python -m src.rl.resume state <run dir>  |  python -m src.rl.resume summary <dir>")
        sys.exit(2)
    if argv[0] == "state":
        print(read_status(argv[1]).get("state", "new"))
    else:
        _summary(argv[1])


if __name__ == "__main__":
    main()
