"""
A small, fully commented tour of this repository: reinforcement learning on
top of a FROZEN pretrained visual representation (PVR), on two toy tasks,
small enough to run on a laptop CPU.

    python train_example.py              # ~45 min on a laptop CPU
    python train_example.py --quick      # a 2-minute smoke run: checks everything runs, learns nothing

What it does
------------
Two encoders and a state-based reference on FourRooms, and the state-based
agent on Pendulum (see TASKS for why), one seed each:

  encoders  resnet18 (ImageNet weights)   -- a pretrained visual representation
            resnet18 (random weights)     -- the same network, never trained: the
                                             "does pretraining matter?" control
            state (no images)             -- the simulator's own state (angle and
                                             velocity; the agent's and goal's cells):
                                             what the task takes without vision
  tasks     FourRooms (13x13 gridworld)   -- 4 discrete moves; reach the goal in the
                                             bottom-right room. Learned with DQN.
            Pendulum-v1                   -- continuous torque; swing up and balance.
                                             Learned with SAC. From pixels it takes
                                             hours on a CPU: --encoders runs it anyway.

With an encoder, the agent never sees the simulator state. Every step, the
env's frame is rendered, passed once through the frozen encoder, and the
agent learns from the resulting 512-number feature vector. Learning curves are
saved to outputs/train_example/learning_curves.png (plus results.csv) after
every run; --figure saves a copy elsewhere too (the README's figure is
`python train_example.py --figure docs/train_example.png`).

How it maps onto the repository
-------------------------------
The real trainers (train_sac.py, train_discrete.py, train_xqc.py, train_drqv2.py)
do the same thing with many more options: fine-tuning the encoder, augmentations,
pixel replay buffers, W&B logging, checkpoints, resumable runs. This script uses
the same building blocks, so reading it is a way into them:

  configs/             Hydra configs. `compose(...)` below builds the same config as
                       `python train_sac.py env=pendulum_pixels embedding=resnet18`.
  src/sac_utils.py     make_env(): builds an env from its config (rendering, resizing,
                       frame stacks, the frozen-encoder wrapper); the SAC networks.
  src/embeddings.py    EmbeddingNet: one interface to every encoder (torchvision,
                       R3M, VIP, MVP, VC-1, CLIP, DINOv2, Voltron, own checkpoints).
  feature_extractor.py FrozenEncoderWrapper: encodes each frame once, at env-step time.
  src/rl/buffer.py     ReplayBuffer (n-step returns, compression, disk storage).
  src/rl/discrete.py   DQN and discrete SAC.

The equivalent full runs (on a GPU, at 224 px and many more steps):

    python train_sac.py      env=pendulum_pixels  embedding=resnet18 +embedding.frame_stack=3
    python train_discrete.py env=fourrooms_pixels embedding=resnet18

Budget notes
------------
On a CPU, the encoder is the cost: ResNet18 takes ~15-25 ms per frame at
84x84 and 4-6x that at the usual 224x224. So this script works at 84x84
(the env renders, then shrinks the frame; the encoder runs at 84x84 too),
encodes each frame only once, and uses short runs. Expect the curves to be
noisy: one seed, few evaluation episodes.
"""

import os

# MuJoCo isn't used here, but src/sac_utils.py imports env packages that read
# these. "egl" needs a GPU; osmesa is the software renderer that works anywhere.
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import argparse
import csv
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.embeddings import EmbeddingNet
from src.rl.buffer import ReplayBuffer
from src.rl.discrete import DQN
from src.sac_utils import Actor, SoftQNetwork, evaluate, make_env

REPO = Path(__file__).resolve().parent
IMAGE_SIZE = 84

# The two encoders to compare. `embedding` is a file in configs/embedding/;
# `pretrained=False` keeps the architecture but starts from random weights.
# `none` is no encoder: the task's state config instead of its pixel config.
# To try another encoder, add a line, e.g. {"embedding": "r3m_resnet18",
# "pretrained": True} (needs the r3m package; docs/RUNNING_EXPERIMENTS.md lists them all).
ENCODERS = {
    "resnet18 (ImageNet)": {"embedding": "resnet18", "pretrained": True},
    "resnet18 (random init)": {"embedding": "resnet18", "pretrained": False},
    "state (no images)": {"embedding": "none"},
}

# Per-task settings. `encoders` are the ones run by default (--encoders
# overrides them). The step counts are what our checks needed; --quick
# replaces them with a smoke-test size.
TASKS = {
    "fourrooms": {
        "encoders": list(ENCODERS),
        "title": "FourRooms (DQN)",
        "config": "config_discrete",   # the config train_discrete.py uses
        "env": "fourrooms_pixels",
        "state_env": "fourrooms_state", # the agent's and the goal's cells, one-hot
        "steps": 20_000,
        "eval_every": 2_000,
        "eval_episodes": 10,
        "metric": "Success rate",
    },
    "pendulum": {
        # From state only by default: from frozen ResNet18 features, SAC was
        # still at about -700 after 18k steps (~1 h per encoder on a laptop
        # CPU; solved is about -150). Pooled features show which side the rod
        # is on, but hardly whether it points up or down. To run it anyway:
        #   python train_example.py --tasks pendulum --encoders "resnet18 (ImageNet)" --steps 50000
        "encoders": ["state (no images)"],
        "title": "Pendulum (SAC, action repeat 2)",
        "config": "config_sac",        # the config train_sac.py uses
        "env": "pendulum_pixels",       # configs/env/pendulum_pixels.yaml
        "state_env": "pendulum",        # configs/env/pendulum.yaml: cos, sin, angular velocity
        # Each action is held for 2 simulator steps: half the frames to
        # encode per second of swinging, and a shorter horizon to learn over.
        "overrides": ["++algo.action_repeat=2"],
        "steps": 10_000,
        "eval_every": 1_000,
        "eval_episodes": 5,
        "metric": "Evaluation return (higher is better)",
    },
}


# ----------------------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------------------

def load_config(task: dict, encoder: dict, seed: int):
    """Compose the repository's Hydra config, exactly as the command line would.

    The overrides are the same strings you would type after `python
    train_sac.py`. The result is an OmegaConf object: cfg.env is the env's
    YAML file, cfg.embedding the encoder's, cfg.algo the agent's settings."""
    if encoder["embedding"] == "none":
        overrides = [f"env={task['state_env']}", "embedding=none"]
    else:
        overrides = [
            f"env={task['env']}",
            f"embedding={encoder['embedding']}",
            f"embedding.pretrained={encoder['pretrained']}",
            f"env.image_size={IMAGE_SIZE}",     # frames shrunk to 84x84 before anything sees them
        ]
    overrides += [
        f"seed={seed}",
        *task.get("overrides", []),
    ]
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        return compose(config_name=task["config"], overrides=overrides)


# ----------------------------------------------------------------------------
# 2. The encoder and the environment
# ----------------------------------------------------------------------------

def build_encoder(cfg, device: str) -> EmbeddingNet:
    """A frozen encoder: frame (uint8 pixels) -> feature vector.

    EmbeddingNet wraps every encoder in the repository behind one interface:
    it resizes and normalises the frames the way the encoder was trained,
    runs the backbone, and returns a (batch, out_size) tensor. Here the
    default ImageNet pipeline (resize to 256, crop 224) is replaced by one
    that keeps the frames at 84x84, which is ~6x cheaper on a CPU."""
    preprocess = {"resize": IMAGE_SIZE, "crop": IMAGE_SIZE,
                  "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
    net = EmbeddingNet(cfg.embedding.name, pretrained=cfg.embedding.pretrained,
                       preprocess=preprocess, disable_cuda=(device == "cpu"))
    net.eval()                          # frozen: BatchNorm statistics stay as loaded
    net.requires_grad_(False)
    return net


def build_env(cfg, encoder, frame_stack: int) -> gym.Env:
    """The env as the agent sees it: each observation is a feature vector.

    make_env() reads cfg.env: Pendulum and FourRooms use the "gym" builder,
    which asks the env to render RGB frames and swaps the observation for the
    rendered frame, resized to env.image_size. Given an encoder, it then adds
    FrozenEncoderWrapper, which encodes each frame once, at env-step time.

    One frame doesn't show which way the pendulum swings, so Pendulum needs
    the last few frames. The full trainers stack frames before the encoder
    (+embedding.frame_stack=3) and encode each of the 3 frames separately on
    every step. Stacking the encoded features instead gives the same vector
    (the 3 per-frame features side by side, `frame_fusion: concat`) with one
    encoder call per step instead of three.

    Without an encoder (the state reference), cfg.env is a state config
    ("state" builder) and the observations are the state vector itself."""
    env = make_env(cfg, encoder)                        # observations: (512,) features, or the state
    if frame_stack > 1:
        env = gym.wrappers.FrameStackObservation(env, frame_stack)   # (3, 512)
        env = gym.wrappers.FlattenObservation(env)                   # (1536,)
    return env


# ----------------------------------------------------------------------------
# 3. The agents: small MLPs on top of the features
# ----------------------------------------------------------------------------

class SAC:
    """Soft Actor-Critic, as in train_sac.py (CleanRL-style): a stochastic
    actor, two Q-networks with slowly-updated target copies, and an entropy
    bonus whose weight alpha is tuned automatically. The networks come from
    src/sac_utils.py; their input LayerNorm puts features from any encoder
    on the same scale (and is left out for a state vector, whose few numbers
    it would distort)."""

    def __init__(self, feat_dim, action_space, device, obs_norm=True, lr=3e-4, gamma=0.99, tau=0.005):
        act_dim = int(np.prod(action_space.shape))
        hidden = [256, 256]
        self.actor = Actor(feat_dim, act_dim, hidden, action_space, obs_norm).to(device)
        self.q1, self.q2 = (SoftQNetwork(feat_dim, act_dim, hidden, obs_norm).to(device) for _ in range(2))
        self.q1_t, self.q2_t = (SoftQNetwork(feat_dim, act_dim, hidden, obs_norm).to(device) for _ in range(2))
        self.q1_t.load_state_dict(self.q1.state_dict())
        self.q2_t.load_state_dict(self.q2.state_dict())
        self.q_opt = torch.optim.Adam([*self.q1.parameters(), *self.q2.parameters()], lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        # Automatic entropy tuning: keep the policy's entropy near -|A|.
        self.target_entropy = -float(act_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.gamma, self.tau = gamma, tau

    def act(self, feats, explore: bool):
        with torch.no_grad():
            sampled, _, mean = self.actor.get_action(feats)
        return sampled if explore else mean      # evaluation uses the mean action

    def update(self, obs, next_obs, actions, rewards, discounts):
        alpha = self.log_alpha.exp().item()
        # Critic: regress Q(s, a) onto r + gamma * (min target Q(s', a') - alpha log pi(a'|s')).
        # `discounts` is gamma^n, or 0 where the episode terminated (Pendulum
        # only truncates at 200 steps, so it never terminates).
        with torch.no_grad():
            next_a, next_logp, _ = self.actor.get_action(next_obs)
            next_q = torch.min(self.q1_t(next_obs, next_a), self.q2_t(next_obs, next_a))
            target = rewards + discounts * (next_q.view(-1) - alpha * next_logp.view(-1))
        q_loss = (F.mse_loss(self.q1(obs, actions).view(-1), target)
                  + F.mse_loss(self.q2(obs, actions).view(-1), target))
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()

        # Actor: pick actions the critics rate highly, minus the entropy cost.
        a, logp, _ = self.actor.get_action(obs)
        actor_loss = (alpha * logp - torch.min(self.q1(obs, a), self.q2(obs, a))).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # Temperature: raise alpha when the policy is less random than the target, lower it otherwise.
        alpha_loss = -(self.log_alpha.exp() * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # Target networks trail the critics slowly (Polyak averaging).
        with torch.no_grad():
            for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                for p, tp in zip(net.parameters(), tgt.parameters()):
                    tp.lerp_(p, self.tau)


def make_agent(task_name, cfg, env, device, total_steps):
    """The agent for the task: SAC for continuous actions, DQN for discrete.

    DQN comes from src/rl/discrete.py, as train_discrete.py uses it (double
    DQN, n-step returns, Huber loss, epsilon-greedy exploration). Its settings
    are configs/algo/dqn.yaml; the short run here needs a few of them scaled
    down."""
    feat_dim = env.observation_space.shape[0]
    obs_norm = cfg.embedding.name is not None          # LayerNorm on features, not on state
    if task_name == "pendulum":
        return SAC(feat_dim, env.action_space, device, obs_norm)
    algo = cfg.algo.copy()
    OmegaConf.update(algo, "total_timesteps", total_steps)
    OmegaConf.update(algo, "target_network_frequency", 500)   # 1000 in the full config
    OmegaConf.update(algo, "epsilon.fraction", 0.3)            # explore for the first 30% of the run
    return DQN(feat_dim, env.action_space.n, algo, obs_norm).to(device)


# ----------------------------------------------------------------------------
# 4. The training loop
# ----------------------------------------------------------------------------

def train(task_name: str, encoder_name: str, seed: int, device: str, quick: bool, steps=None) -> list:
    task, enc = TASKS[task_name], ENCODERS[encoder_name]
    steps = 1_500 if quick else (steps or task["steps"])
    eval_every = 500 if quick else task["eval_every"]
    eval_episodes = 1 if quick else task["eval_episodes"]
    warmup = 500 if quick else 1_000      # random actions first, to fill the buffer
    batch_size = 128                      # 256 in the full configs; halves the CPU cost of an update

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = load_config(task, enc, seed)
    from_pixels = cfg.embedding.name is not None
    encoder = build_encoder(cfg, device) if from_pixels else None
    # Pendulum's velocity needs 3 frames; FourRooms is fully visible in one,
    # and the state vectors already hold everything.
    frame_stack = 3 if task_name == "pendulum" and from_pixels else 1
    env = build_env(cfg, encoder, frame_stack)
    eval_env = build_env(cfg, encoder, frame_stack)        # separate, so evaluation doesn't cut training episodes
    agent = make_agent(task_name, cfg, env, device, steps)
    discrete = task_name == "fourrooms"

    # The replay buffer stores the FEATURES (a few KB per step), never the
    # frames: with a frozen encoder they never change, so there's nothing to
    # re-encode. DQN learns from 3-step returns; SAC from single steps.
    buffer = ReplayBuffer(
        capacity=steps, obs_shape=env.observation_space.shape,
        action_dim=1 if discrete else int(np.prod(env.action_space.shape)),
        device=device, nstep=3 if discrete else 1, gamma=0.99,
    )

    def to_tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device).unsqueeze(0)

    # evaluate() (src/sac_utils.py) plays full episodes without exploration
    # and returns their mean return (and success rate, for envs with one).
    # The same reset seeds every time, so evaluations differ only by the agent.
    eval_seeds = [10_000 + i for i in range(eval_episodes)]
    if discrete:
        greedy = lambda f: agent.act(f, 0, explore=False)
    else:
        greedy = lambda f: agent.act(f, explore=False)

    def run_eval(step):
        stats = evaluate(greedy, eval_env, eval_episodes, device, seeds=eval_seeds)
        # FourRooms pays +1 at the goal and nothing else, so its return is the success rate.
        rows.append({"task": task_name, "encoder": encoder_name, "seed": seed,
                     "step": step, "value": stats["return_mean"]})
        rate = (step - start_step) / max(time.time() - t0, 1e-9)
        print(f"  [{task_name} | {encoder_name}] step {step:>6,}/{steps:,}  "
              f"eval {stats['return_mean']:8.2f}  ({rate:.0f} steps/s)", flush=True)

    rows = []
    t0, start_step = time.time(), 0
    run_eval(0)                       # the untrained agent: the curve's starting point
    obs, _ = env.reset(seed=seed)
    for step in range(1, steps + 1):
        # -- act ---------------------------------------------------------------
        if step <= warmup:
            action = env.action_space.sample()
        else:
            a = (agent.act(to_tensor(obs), step, explore=True) if discrete
                 else agent.act(to_tensor(obs), explore=True))
            action = int(a.item()) if discrete else a.squeeze(0).cpu().numpy()

        # -- step the env: render -> resize -> encode happens inside -------------
        next_obs, reward, terminated, truncated, _ = env.step(action)

        # -- store the transition ------------------------------------------------
        # `terminated` (reached the goal) stops the return; `truncated` (time
        # limit) doesn't: the value after a time-out is still bootstrapped.
        stored_action = np.array([action], dtype=np.float32) if discrete else action
        buffer.add(obs, next_obs, stored_action, reward, terminated, truncated)
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()

        # -- learn: one gradient step per env step, from a random minibatch ----
        if step > warmup:
            b_obs, b_next, b_act, b_rew, b_disc = buffer.sample(batch_size)
            if discrete:
                loss, _ = agent.critic_loss(b_obs, b_act.view(-1).long(), b_rew, b_disc, b_next)
                agent.critic_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.q.parameters(), 10.0)
                agent.critic_opt.step()
                agent.update_targets(step)
            else:
                agent.update(b_obs, b_next, b_act, b_rew, b_disc)

        if step % eval_every == 0:
            run_eval(step)

    env.close()
    eval_env.close()
    return rows


# ----------------------------------------------------------------------------
# 5. Plots
# ----------------------------------------------------------------------------

# One colour per encoder, in ENCODERS order; the state reference is grey and dashed.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
STATE_STYLE = {"color": "#8a8984", "ls": "--"}


def plot(rows: list, paths: list) -> None:
    import matplotlib
    matplotlib.use("Agg")                # write a file; no window needed
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(TASKS), figsize=(5.5 * len(TASKS), 4), constrained_layout=True)
    for ax, (task_name, task) in zip(np.atleast_1d(axes), TASKS.items()):
        pixel_encoders = [e for e in ENCODERS if ENCODERS[e]["embedding"] != "none"]
        shown = []
        for enc in ENCODERS:
            pts = sorted((r["step"], r["value"]) for r in rows
                         if r["task"] == task_name and r["encoder"] == enc)
            if not pts:
                continue
            x, y = zip(*pts)
            # The state reference sits underneath, so curves that overlap it stay visible.
            style = ({**STATE_STYLE, "zorder": 1} if enc not in pixel_encoders
                     else {"color": COLORS[pixel_encoders.index(enc) % len(COLORS)], "zorder": 2})
            ax.plot(x, y, lw=2, marker="o", ms=4, label=enc, **style)
            shown.append(enc)
        if not shown:
            ax.set_visible(False)
            continue
        only_state = all(e not in pixel_encoders for e in shown)
        ax.set_title(task["title"] + (" from state" if only_state else ""), loc="left", fontsize=11)
        ax.set_xlabel("Agent steps (actions)")
        ax.set_ylabel(task["metric"])
        if task_name == "fourrooms":
            ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        if len(shown) > 1:               # one curve: the title names it
            ax.legend(frameon=False, fontsize=8, loc="best")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        print(f"Learning curves: {path}")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 6. Main
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="tiny smoke run (~2 min): checks it runs, learns nothing")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--encoders", nargs="+", default=None, choices=list(ENCODERS),
                   help="run these on every task (default: each task's own list in TASKS)")
    p.add_argument("--steps", type=int, default=None, help="steps per run (default: each task's own)")
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1),
                   help="CPU threads for torch. More is often slower: these networks are small")
    p.add_argument("--out", default="outputs/train_example")
    p.add_argument("--figure", default=None,
                   help="also save the figure here (the README's: docs/train_example.png)")
    p.add_argument("--replot", action="store_true",
                   help="redraw the figure from <out>/results.csv without training")
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    figures = [out / "learning_curves.png"] + ([Path(args.figure)] if args.figure else [])
    if args.replot:
        with open(out / "results.csv") as f:
            rows = [{**r, "step": int(r["step"]), "value": float(r["value"])} for r in csv.DictReader(f)]
        plot(rows, figures)
        return
    print(f"device: {args.device}, encoders: {list(ENCODERS)}, tasks: {args.tasks}")

    rows = []
    for task_name in args.tasks:
        for encoder_name in args.encoders or TASKS[task_name]["encoders"]:
            t = time.time()
            rows += train(task_name, encoder_name, args.seed, args.device, args.quick, args.steps)
            print(f"  done in {(time.time() - t) / 60:.1f} min\n")
            # Saved after every run, so an interrupted session keeps what finished.
            with open(out / "results.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["task", "encoder", "seed", "step", "value"])
                w.writeheader()
                w.writerows(rows)
            plot(rows, figures)


if __name__ == "__main__":
    main()
