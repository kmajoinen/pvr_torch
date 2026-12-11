<a rel="license" href="http://creativecommons.org/licenses/by-nc/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-nc/4.0/">Creative Commons Attribution-NonCommercial 4.0 International License</a>.

---

# Pre-trained visual representations for control

This repository trains visual encoders and measures how well they serve as
the eyes of a control agent. An agent sees only camera frames. A
pretrained encoder turns each frame into a feature vector, and a small
policy learns from the features, with reinforcement learning or behavioural
cloning. The encoder is either frozen or fine-tuned along with the policy.

It grew out of the code for [The (Un)Surprising Effectiveness of
Pre-Trained Vision Models for Control](https://arxiv.org/abs/2203.03580)
(Parisi et al., ICML 2022). It has since been rebuilt on Gymnasium and plain
PyTorch training loops, with Habitat replaced by MuJoCo and navigation
benchmarks. The original README is in the git history.

## Quick start

```bash
conda env create -f environment.yml        # or: pip install -r requirements.txt
conda activate pvr_torch
python train_example.py                    # ~45 min on a laptop CPU
```

`train_example.py` is a commented tour of the repository in one file:
- **FourRooms gridworld (DQN):** an agent learns from what a frozen ResNet18
  sees, once with ImageNet weights and once with random weights. A third
  agent learns from the true state as a reference.
- **Pendulum (SAC):** from state. From pixels, Pendulum takes hours on a
  CPU; `--encoders` runs it anyway.

It writes learning curves to `outputs/train_example/learning_curves.png`.
`python train_example.py --quick` checks in a few minutes that everything
runs, without learning anything.

![Learning curves from train_example.py](docs/train_example.png)

The figure above is `python train_example.py --figure docs/train_example.png`
(one seed, CPU).

## How it fits together

```
 pretrain.py ──► encoder checkpoint ──► train_*.py ──► learning curves (W&B, outputs/)
 (objective × data            │          (env + encoder + agent)
  × architecture × aug.)      │
                published encoders (R3M, VIP, MVP, VC-1, DINOv2, CLIP, ...)
```

**Scripts**

| script | what it does |
|---|---|
| `train_example.py` | the small, commented example above |
| `train_sac.py` | SAC on any continuous-action env; the main RL script |
| `train_xqc.py` | XQC (SAC with normalised networks and a categorical critic) |
| `train_drqv2.py` | DrQ-v2's agent |
| `train_discrete.py` | DQN or discrete SAC, for the navigation and gridworld envs |
| `train_bc.py` | behavioural cloning from offline datasets |
| `pretrain.py` | encoder pretraining: supervised, MoCo v2, MAE/MVP, R3M, VIP |
| `probe_encoder.py` | checks whether an encoder's features show the task state |

All of them share the same encoder, augmentation, replay buffer and logging
code, so an option means the same thing everywhere.

**Code**

| where | what |
|---|---|
| `configs/` | Hydra configs, one folder per choice: `env/`, `embedding/`, `algo/`, `augmentation/`, `experiment/`, ... |
| `src/embeddings.py` | `EmbeddingNet`: one interface to every encoder, with its input pipeline and checkpoint loading |
| `src/sac_utils.py` | `make_env()`, which builds any env from its config; SAC networks; evaluation |
| `src/rl/` | replay buffer, shared setup for the RL scripts, DQN, DrQ-v2, XQC, resumable runs |
| `src/losses.py` | pretraining objectives and auxiliary losses for RL/BC, in one registry |
| `src/augmentations.py` | image augmentations |
| `src/data/` | pretraining datasets (video clips, images) and their preparation scripts |
| `run/` | Slurm scripts for the experiments (Triton; `run/roihu/` for CSC Roihu) |
| `tests/` | pytest suite, including parity tests against official implementations |

**Every choice is a command-line option.** Choose a file per config group,
then override any value:

```bash
python train_sac.py env=dm_control_pixels embedding=r3m_resnet50                 # frozen R3M on cheetah-run
python train_sac.py env=adroit_door_pixels embedding=vip_resnet50 encoder.grads=critic augmentation=random_shift
python train_discrete.py env=vizdoom_pixels embedding=resnet18                    # DQN on ViZDoom
python train_sac.py env=pendulum embedding=none                                   # from state, no encoder
python pretrain.py +experiment=r3m pretrain_data=auto pretrain_data.root=/path/to/videos
```

## What's included

- **Environments:**
  - DeepMind Control;
  - Adroit (door, hammer, pen, relocate);
  - Franka Kitchen;
  - Meta-World;
  - Shadow Dexterous Hand;
  - Pendulum, BipedalWalker, CarRacing;
  - FourRooms, MiniGrid;
  - Atari;
  - MiniWorld, ViZDoom;
  - Craftium (experimental).

  Each has pixel and, where the env has one, state observations.
- **Encoders:**
  - torchvision ResNets and ViTs;
  - R3M, VIP, LIV, MVP, VC-1, Voltron;
  - CLIP and OpenCLIP, DINOv2, MAE;
  - the 2022 paper's MoCo models;
  - any checkpoint `pretrain.py` writes.

  Optionally truncated at an intermediate layer, with an output head.
- **Encoder training in RL/BC:**
  - frozen, or fine-tuned by the critic, actor or policy loss;
  - auxiliary losses: reconstruction, contrastive, MAE, ...;
  - augmentations;
  - a two-stream frozen + trainable encoder.

## Documentation

| file | read it for |
|---|---|
| [`docs/GUIDE.md`](docs/GUIDE.md) | the shape of the repo, running things, adding datasets, augmentations, losses and encoders |
| [`docs/RUNNING_EXPERIMENTS.md`](docs/RUNNING_EXPERIMENTS.md) | every script, environment, encoder and option in detail |
| [`docs/CAPABILITIES.md`](docs/CAPABILITIES.md) | what pretraining can do today, with status labels |
| [`docs/DATASETS.md`](docs/DATASETS.md) | preparing and checking pretraining data |

## Tests

```bash
python -m pytest tests -q
```

Some tests skip themselves when an optional package (an env or an encoder)
isn't installed.
