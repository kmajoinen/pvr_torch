"""Continuing RL runs (src/rl/resume.py): a run stopped in chunks and resumed
-- its buffer rebuilt by replaying the logged actions -- ends exactly where an
uninterrupted run does; the buffer's own save/load; the gate; signals; the
refusals (changed settings, a non-reproducing env, finished and discarded
runs); the status command."""

import json
import os
import signal
import subprocess
import sys

import numpy as np
import pytest
import torch

from src.rl.buffer import ReplayBuffer
import src.rl.resume as resume
from src.rl.resume import RunControl, TransitionLog, config_changes, episode_seed, read_status

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# The training subprocesses: unbuffered output (the signal test reads it as it
# comes), and 2 threads each -- tiny networks gain nothing from every core.
ENV = {**os.environ, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "osmesa"), "PYTHONUNBUFFERED": "1",
       "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
SMALL = ["embedding=none", "device=cpu", "perf.amp_bf16=false", "wandb.enabled=false", "algo.buffer_size=5000",
         "algo.batch_size=32", "algo.log_frequency=200"]


def _run(script, run_dir, *overrides, check=True):
    cmd = [sys.executable, os.path.join(ROOT, script), *SMALL, *overrides, f"hydra.run.dir={run_dir}"]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600, env=ENV)
    if check and p.returncode != 0:
        raise AssertionError(f"{script} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    return p


def _final(run_dir):
    return torch.load(os.path.join(run_dir, "final_checkpoint.pt"), weights_only=False)


def _same_networks(a, b, keys):
    for k in keys:
        for n in a[k]:
            assert torch.equal(a[k][n], b[k][n]), (k, n)


# (script, its settings, the networks final_checkpoint.pt holds). Small
# networks and few steps: what's tested is the continuation, not learning.
_SHORT = ["algo.total_timesteps=500", "algo.learning_starts=100", "algo.eval_frequency=250", "algo.n_episodes_test=1"]
TRAINERS = [
    ("train_xqc.py", ["env=pendulum", *_SHORT, "algo.critic_hidden=[64,64]", "algo.actor_hidden=[64,64]"],
     ["actor", "critic", "critic_target"]),
    ("train_sac.py", ["env=pendulum", *_SHORT, "algo.net_arch=[64,64]"], ["actor", "qf1", "qf2"]),
    ("train_drqv2.py", ["env=pendulum", *_SHORT, "algo.hidden_dim=64"], ["actor", "critic"]),
    ("train_discrete.py", ["env=fourrooms_state", *_SHORT, "algo.net_arch=[64,64]", "algo.eval_epsilon=0.1"],
     ["agent"]),
]


@pytest.mark.parametrize("script, settings, nets", TRAINERS, ids=[t[0] for t in TRAINERS])
def test_a_chunked_resumed_run_ends_exactly_like_an_uninterrupted_one(tmp_path, script, settings, nets):
    # Stops at 230 and 460: mid-episode, after updates began, so the replay
    # also restores a half-run episode and the optimizers carry state.
    chunked, straight = tmp_path / "chunked", tmp_path / "straight"
    for _ in range(3):
        _run(script, chunked, *settings, "resume.chunk=230", "resume.buffer=replay")
    assert read_status(chunked)["state"] == "finished"
    _run(script, straight, *settings)
    _same_networks(_final(chunked), _final(straight), nets)


def test_resume_from_frozen_pixel_features(tmp_path):
    # Frames rendered and encoded again during the replay (FrozenEncoderWrapper):
    # features in the buffer, as in the frozen benchmark runs.
    settings = ["env=pendulum_pixels", "embedding=random", "env.image_size=32", "buffer_obs=features",
                "algo.total_timesteps=500",
                "algo.learning_starts=200", "algo.eval_frequency=250", "algo.n_episodes_test=1",
                "algo.critic_hidden=[64,64]", "algo.actor_hidden=[64,64]"]
    chunked, straight = tmp_path / "chunked", tmp_path / "straight"
    _run("train_xqc.py", chunked, *settings, "resume.chunk=250", "resume.buffer=replay")
    p = _run("train_xqc.py", chunked, *settings, "resume.chunk=250", "resume.buffer=replay")
    assert "buffer rebuilt" in p.stdout
    _run("train_xqc.py", straight, *settings)
    _same_networks(_final(chunked), _final(straight), ["actor", "critic"])


XQC = ["env=pendulum", "algo.total_timesteps=600", "algo.learning_starts=150", "algo.eval_frequency=200",
       "algo.n_episodes_test=1", "algo.critic_hidden=[64,64]", "algo.actor_hidden=[64,64]"]


def test_the_gate_discards_skips_and_can_be_overridden(tmp_path):
    # Evaluations at 200 and 400; the gate is due at 300, so it decides at 400
    # on the mean of both.
    gate = ["gate.at=0.5", "gate.threshold=1000", "gate.action=stop", "gate.window=2"]
    p = _run("train_xqc.py", tmp_path, *XQC, *gate)
    s = read_status(tmp_path)
    assert s["state"] == "discarded" and s["step"] == 400 and s["checkpoint"]
    assert s["gate"]["passed"] is False and s["gate"]["window"] == 2 and "GATE" in p.stdout
    # A state buffer is saved by default (auto), but a discarded run keeps none.
    assert s["buffer"] == "saved" and not any(n.startswith("replay_buffer_") for n in os.listdir(tmp_path))
    p = _run("train_xqc.py", tmp_path, *XQC, *gate)                   # resubmitted: does nothing
    assert "was discarded" in p.stdout and read_status(tmp_path)["state"] == "discarded"
    p = _run("train_xqc.py", tmp_path, *XQC, *gate[:-1], "gate.action=record")   # continued anyway
    assert "buffer rebuilt" in p.stdout and read_status(tmp_path)["state"] == "finished"
    p = _run("train_xqc.py", tmp_path, *XQC)                          # finished: nothing to do
    assert "nothing to do" in p.stdout


def test_a_gate_without_threshold_only_records(tmp_path):
    _run("train_xqc.py", tmp_path, *XQC, "gate.at=300")
    s = read_status(tmp_path)
    assert s["state"] == "finished" and s["gate"]["step"] == 400 and s["gate"]["passed"] is None


def test_changed_settings_are_refused(tmp_path):
    _run("train_xqc.py", tmp_path, *XQC, "resume.chunk=300")
    p = _run("train_xqc.py", tmp_path, *XQC, "resume.chunk=300", "algo.batch_size=64", check=False)
    assert p.returncode != 0 and "algo.batch_size" in p.stderr
    _run("train_xqc.py", tmp_path, *XQC, "resume.chunk=300", "gate.at=500")   # gate/resume may change


def test_a_replay_that_doesnt_reproduce_stops_the_job(tmp_path):
    _run("train_xqc.py", tmp_path, *XQC, "resume.chunk=300", "resume.buffer=replay")
    path = tmp_path / "replay_log.npz"
    d = dict(np.load(path))
    d["reward"][150] += 1.0
    np.savez(path, **d)
    p = _run("train_xqc.py", tmp_path, *XQC, "resume.buffer=replay", check=False)
    assert p.returncode != 0 and "replaying step 150" in p.stderr


def test_a_saved_buffer_resumes_again_and_again(tmp_path):
    # auto -> saved for a state buffer. Stops at 230 and 460, mid-episode:
    # each resume cuts the episode, and the log records the cut.
    _run("train_xqc.py", tmp_path, *XQC, "resume.chunk=230")
    assert read_status(tmp_path)["buffer"] == "saved" and (tmp_path / "replay_buffer_000000230").is_dir()
    for step, state in ((460, "paused"), (600, "finished")):
        p = _run("train_xqc.py", tmp_path, *XQC, "resume.chunk=230")
        assert "buffer loaded" in p.stdout and "is cut" in p.stdout
        assert read_status(tmp_path)["state"] == state and read_status(tmp_path)["step"] == step
    assert not any(n.startswith("replay_buffer_") for n in os.listdir(tmp_path))   # removed when finished
    restarts = np.flatnonzero(np.load(tmp_path / "replay_log.npz")["restart"])
    assert list(restarts) == [229, 459]


def test_a_saved_run_can_switch_to_replay(tmp_path):
    # Two saved-buffer jobs (one cut at 230), then the buffer is gone: the
    # next job rebuilds it from the log, ending the cut episode where it was cut.
    for _ in range(2):
        _run("train_xqc.py", tmp_path, *XQC, "resume.chunk=230")
    for n in os.listdir(tmp_path):
        if n.startswith("replay_buffer_"):
            import shutil
            shutil.rmtree(tmp_path / n)
    p = _run("train_xqc.py", tmp_path, *XQC, "resume.chunk=230", "resume.buffer=replay")
    assert "buffer rebuilt" in p.stdout and read_status(tmp_path)["state"] == "finished"


def test_a_signal_saves_and_stops(tmp_path):
    cmd = [sys.executable, os.path.join(ROOT, "train_xqc.py"), *SMALL, "env=pendulum",
           "algo.total_timesteps=20000", "algo.learning_starts=200", "algo.eval_frequency=10000",
           "algo.critic_hidden=[64,64]", "algo.actor_hidden=[64,64]", f"hydra.run.dir={tmp_path}"]
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)
    for line in p.stdout:
        if "qf_loss" in line:                                         # training has started
            p.send_signal(signal.SIGUSR1)
            break
    out = p.communicate(timeout=300)[0]
    assert p.returncode == 0, out
    s = read_status(tmp_path)
    assert s["state"] == "preempted" and 200 < s["step"] < 20000 and "got SIGUSR1" in out


def test_status_command(tmp_path):
    _run("train_xqc.py", tmp_path / "a", *XQC, "resume.chunk=300")
    out = subprocess.run([sys.executable, "-m", "src.rl.resume", "state", str(tmp_path / "a")],
                         cwd=ROOT, capture_output=True, text=True, env=ENV).stdout.strip()
    assert out == "paused"
    out = subprocess.run([sys.executable, "-m", "src.rl.resume", "state", str(tmp_path / "none")],
                         cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert out == "new"
    table = subprocess.run([sys.executable, "-m", "src.rl.resume", "summary", str(tmp_path)],
                           cwd=ROOT, capture_output=True, text=True).stdout
    assert "a" in table and "paused" in table and "300/600" in table


# ── units ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("compression, storage", [("none", "ram"), ("zlib", "ram"), ("none", "disk")])
def test_buffer_save_load_round_trip(tmp_path, compression, storage):
    def fill(rb, n):
        rng = np.random.default_rng(0)
        for t in range(n):
            o = rng.integers(0, 255, (4, 4, 3), dtype=np.uint8)
            rb.add(o, o, rng.standard_normal(2), float(t), t % 37 == 36, t % 50 == 49)

    kw = dict(obs_dtype=np.uint8, nstep=3, compression=compression, storage=storage,
              storage_dir=str(tmp_path / "disk"))
    a = ReplayBuffer(100, (4, 4, 3), 2, "cpu", **kw)
    fill(a, 260)                                                       # wrapped: the ring's offset is nonzero
    half = ReplayBuffer(100, (4, 4, 3), 2, "cpu", **kw)               # and one that isn't full
    fill(half, 30)
    half.save(str(tmp_path / "half"))
    back = ReplayBuffer(100, (4, 4, 3), 2, "cpu", **kw)
    back.load(str(tmp_path / "half"))
    assert len(back) == len(half)
    a.save(str(tmp_path / "saved"))
    b = ReplayBuffer(100, (4, 4, 3), 2, "cpu", **kw)
    b.load(str(tmp_path / "saved"))
    # A compressed buffer can hold fewer slots than its capacity once its arena wraps.
    assert len(b) == len(a) >= 90
    np.random.seed(5)
    x = a.sample(64)
    np.random.seed(5)
    y = b.sample(64)
    # Same slots in the same order from the oldest: the same draws give the same batch.
    for u, v in zip(x, y):
        assert torch.equal(u, v)


def test_cutting_the_episode_at_the_last_slot():
    rb = ReplayBuffer(50, (1,), 1, "cpu", nstep=3)
    for t in range(5):                                  # an episode, interrupted after 5 steps
        rb.add(np.array([t]), np.array([t + 1]), [0.5], 1.0, False, False)
    rb.end_episode_at_last_slot()
    assert rb.is_final[4] and rb.done[4] and rb.done[3] and not rb.terminated[3]
    for t in range(10, 20):                             # the next episode
        rb.add(np.array([t]), np.array([t + 1]), [0.5], 1.0, False, t == 19)
    # No transition of the cut episode (slots 0-3; slot 4 is its final
    # observation now) reaches into the next one, n-step windows included.
    idx, next_idx, _, _ = rb._indices(500)
    assert 4 not in idx and all(j <= 4 for i, j in zip(idx, next_idx) if i < 5)
    rb.end_episode_at_last_slot()                       # already ended: unchanged
    assert not rb.is_final[(rb.pos - 2) % 50]


def _control(tmp_path, **resume_cfg):
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({"seed": 1, "resume": {"enabled": True, **resume_cfg}, "gate": {}})
    return RunControl(cfg, str(tmp_path), 1000)


def test_a_run_held_by_a_live_job_is_left_alone(tmp_path, monkeypatch):
    (tmp_path / "run_status.json").write_text(json.dumps({"state": "running", "step": 10, "job_id": "111"}))
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    monkeypatch.setattr(resume, "_job_alive", lambda job: job == "111")
    assert _control(tmp_path).skip == "running elsewhere"
    monkeypatch.setattr(resume, "_job_alive", lambda job: False)      # that job is gone (e.g. killed)
    assert _control(tmp_path).skip is None


@pytest.mark.parametrize("answer, in_slurm, alive", [
    ((0, "  111  gpu  run ...", ""), True, True),                      # listed
    ((0, "", ""), True, False),                                        # finished, not listed any more
    ((1, "", "slurm_load_jobs error: Invalid job id specified"), True, False),   # long gone
    ((1, "", "slurm_load_jobs error: Socket timed out on send/recv"), True, True),   # can't tell: alive
    (OSError("no squeue"), True, True),                                # no squeue inside a job: alive
    (OSError("no squeue"), False, False),                              # no Slurm at all
])
def test_job_alive_fails_closed_inside_slurm(monkeypatch, answer, in_slurm, alive):
    def fake_run(cmd, **kwargs):
        # The exact call: the long --jobs= form, live states only.
        assert cmd == ["squeue", "-h", "--states=PENDING,RUNNING,SUSPENDED,COMPLETING,CONFIGURING", "--jobs=111"]
        if isinstance(answer, Exception):
            raise answer
        return subprocess.CompletedProcess(cmd, answer[0], answer[1], answer[2])
    monkeypatch.setattr(subprocess, "run", fake_run)
    if in_slurm:
        monkeypatch.setenv("SLURM_JOB_ID", "222")
    else:
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert resume._job_alive("111") is alive


def test_a_failed_buffer_write_leaves_a_log_only_checkpoint(tmp_path, monkeypatch):
    run = _control(tmp_path, buffer="saved")
    rb = ReplayBuffer(50, (2,), 1, "cpu")
    for t in range(5):
        rb.add(np.zeros(2), np.zeros(2), [0.0], 0.0, False)
        run.record(np.float32([0.0]), np.float32([0.0]), 0.0, False, False)
    run.buffer_mode = "saved"
    (tmp_path / "replay_buffer_000000001").mkdir()                       # an older copy

    def full(path):
        os.makedirs(path)
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(rb, "save", full)
    run.save(5, {}, {}, rb)
    ckpt = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    assert ckpt["buffer_dir"] is None and ckpt["step"] == 5
    assert not any(n.startswith("replay_buffer_") for n in os.listdir(tmp_path))
    assert (tmp_path / "replay_log.npz").is_file() and read_status(tmp_path)["checkpoint"]


def test_a_signal_stops_every_later_run_in_the_process(tmp_path, monkeypatch):
    monkeypatch.setattr(resume, "_SIGNAL", [signal.SIGUSR1])
    assert _control(tmp_path).skip == "signalled"


def test_buffer_load_refuses_another_shape(tmp_path):
    a = ReplayBuffer(10, (2,), 1, "cpu")
    a.add(np.zeros(2), np.zeros(2), [0.0], 0.0, False)
    a.save(str(tmp_path))
    with pytest.raises(ValueError, match="doesn't match"):
        ReplayBuffer(10, (3,), 1, "cpu").load(str(tmp_path))


def test_episode_seeds_are_fixed_and_distinct():
    assert episode_seed(1, 0) == episode_seed(1, 0)
    assert len({episode_seed(1, e) for e in range(1000)} | {episode_seed(2, 0)}) == 1001


def test_transition_log_round_trip(tmp_path):
    log = TransitionLog(10)
    for t in range(6):
        log.record(np.float32([t, -t]), np.float32([t / 2, 0]), t * 0.5, t == 2, t == 5)
    log.save(str(tmp_path / "l.npz"))
    back = TransitionLog(10)
    back.load(str(tmp_path / "l.npz"), 4)
    assert back.n == 4 and np.array_equal(back.env_action[:4], log.env_action[:4])
    assert list(back.terminated[:4]) == [False, False, True, False]


def test_config_changes():
    old = {"algo": {"lr": 1, "buffer_size": 5}, "resume": {"chunk": 1}, "gate": {"at": None}, "seed": 1}
    new = {"algo": {"lr": 2, "buffer_size": 5}, "resume": {"chunk": 2}, "gate": {"at": 3}, "seed": 1}
    assert config_changes(old, new) == ["algo.lr"]
