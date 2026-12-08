"""
Setup shared by the off-policy scripts (train_sac.py, train_drqv2.py), so
each script only holds its own algorithm: the encoder and its augmentations
(EncoderStack), the encode helpers (Encoding), the encoder's optimizer and
aux losses (EncoderOptim), the wandb run (init_wandb) and saved encoders
(encoder_record).

What each setting means is documented where it's validated
(src/encoder_config.py) and in RUNNING_EXPERIMENTS.md.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from omegaconf import OmegaConf

from src.encoder_config import check_head_is_trained
from src.losses import (aux_grad_views, backbone_parameters, build_aux_losses, clip_encoder_grads,
                        encoder_param_groups)


# ------------------------------------------------------------------------------
# Encoder and augmentations
# ------------------------------------------------------------------------------

@dataclass
class EncoderStack:
    net: Optional[nn.Module]           # EmbeddingNet, or None for state observations
    aug: Optional[nn.Module]           # the task view's augmentation
    strong: Optional[nn.Module]        # augmentation.strong
    pixels_in_buffer: bool             # final decision, after the memory guard
    buffer_reason: str
    trainable: object                  # 'none' | 'all' | 'head' | tuple of module names
    bn_ref: Optional[dict]             # BatchNorm statistics as loaded (bn=adapt)


def build_encoder_stack(cfg, enc, emb_kwargs, device, pixels_in_buffer: bool,
                        buffer_reason: str) -> EncoderStack:
    emb_name = cfg.embedding.get("name", None)
    if emb_name is None:
        return EncoderStack(None, None, None, pixels_in_buffer, buffer_reason, "none", None)

    from src.augmentations import build_augmentation
    from src.two_stream import build_embedding_net

    # Only ever non-None on the pixel path (resolve_buffer_obs guarantees
    # augmentation => pixels), so this banner means it really runs.
    aug = build_augmentation(cfg.augmentation)
    if aug is not None:
        aug = aug.to(device)
        print(
            f"Augmentation: {enc.aug_name}  stage={enc.aug_stage}"
            f"  params={dict(cfg.augmentation.get('params') or {})}"
            "  (replay-batch encodes only; rollouts/eval stay clean)"
        )
    strong = None
    if enc.strong_name is not None:
        strong = build_augmentation(cfg.augmentation.strong).to(device)
        print(
            f"Strong view: {enc.strong_name}  weight={enc.strong_weight}"
            f"  params={dict(cfg.augmentation.strong.get('params') or {})}"
            "  (on top of the task view; critic loss only)"
        )

    # embedding.two_stream: a TwoStreamEncoder around it (src/two_stream.py),
    # which needs to know which modules train.
    net = build_embedding_net(
        cfg, enc.trainable if enc.trains else "none",
        embedding_name=emb_name,
        pretrained=bool(cfg.embedding.get("pretrained", True)),   # false: random weights (a control)
        train=enc.trains,
        disable_cuda=(str(device) == "cpu"),
        model_dir=cfg.model_dir,
        input_size=cfg.env.get("image_size"),
        **emb_kwargs,
    )
    # eval() ALWAYS, even while weights train: freeze BatchNorm running
    # stats (encoder.bn=adapt switches only the BatchNorm layers, during
    # updates). Trainability is controlled purely via requires_grad.
    net.eval()
    check_head_is_trained(net, enc.trains, enc.trainable)
    trainable = enc.trainable if enc.trains else "none"
    net.set_trainable(trainable)
    if net.trainable_modules:
        print("Trainable modules: " + ", ".join(f"{q} ({n / 1e6:.2f}M)" for q, n in net.trainable_modules.items()))
    bn_ref = None
    if enc.bn_adapt:
        if not net.has_batchnorm():
            where = " in encoder.trainable's modules" if net.trainable_modules else ""
            raise ValueError(f"encoder.bn=adapt, but {emb_name!r} has no BatchNorm layers{where}")
        bn_ref = net.bn_stats()   # as loaded; for train/bn_stat_drift
    print(
        f"\nEmbedding: {emb_name}  →  obs_size: {net.out_size}"
        f"  (trainable={trainable if isinstance(trainable, str) else '[' + ', '.join(trainable) + ']'})"
        + "".join(f"  {k}={v}" for k, v in emb_kwargs.items())
    )
    head_params = sum(p.numel() for p in net.head.parameters())
    if head_params:
        print(f"Encoder head: {head_params / 1e6:.1f}M parameters")

    # The fast path stores features; when a wide output (e.g. head=flatten
    # on an early layer) makes each feature vector bigger than the frame it
    # came from, pixels are the cheaper thing to store.
    frame_side = cfg.env.get("image_size")
    if (not pixels_in_buffer and str(cfg.get("buffer_obs", "auto")) == "auto"
            and frame_side):
        frame_bytes = 3 * net.frame_stack * frame_side ** 2
        feat_bytes = 4 * net.out_size
        if feat_bytes > frame_bytes:
            pixels_in_buffer = True
            buffer_reason = (
                f"pixels (auto: a {net.out_size}-dim float32 feature "
                f"takes {feat_bytes / frame_bytes:.1f}x the memory of a "
                f"{frame_side}px frame; every update re-encodes the batch)"
            )
    return EncoderStack(net, aug, strong, pixels_in_buffer, buffer_reason, trainable, bn_ref)


class Encoding:
    """Encode helpers for the pixel path, in three steps so augmentation sits
    between preprocessing and the encoder (at the encoder's input resolution)
    and a view can be encoded more than once without re-drawing it (see
    src/views.py)."""

    def __init__(self, stack: EncoderStack, device, amp_bf16: bool):
        self.net, self.aug, self.strong = stack.net, stack.aug, stack.strong
        self.device = device
        self.amp = amp_bf16 and device.type == "cuda"
        self._grad_contract_checked = False

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp)

    def preprocess(self, obs_batch) -> torch.Tensor:
        """(B, H, W, C) uint8 (tensor or ndarray) -> float (B, C, h, w) in
        [0, 1] at the encoder's input resolution. Same layout/dtype contract
        as FrozenEncoderWrapper."""
        x = (
            torch.as_tensor(np.ascontiguousarray(obs_batch))
            if not torch.is_tensor(obs_batch)
            else obs_batch
        )
        x = x.to(self.device).permute(0, 3, 1, 2)
        with torch.no_grad(), self._autocast():
            return self.net.preprocess(x)

    def augment(self, x: torch.Tensor) -> torch.Tensor:
        """Replay-batch views only -- never rollout-time action selection or
        eval(), where the encoder should see the real observation. Runs in
        fp32, outside autocast: it's cheap next to the encoder, and under
        autocast kornia's convolutions (e.g. blur) would compute the
        augmented view in bf16 -- the output is still fp32, but rounded by
        up to ~2 uint8 levels while the clean view stays exact."""
        with torch.no_grad():
            return self.aug(x)

    def strong_augment(self, x: torch.Tensor) -> torch.Tensor:
        """The strong view (augmentation.strong), applied on top of the task
        view; same conventions as augment()."""
        with torch.no_grad():
            return self.strong(x)

    def featurize(self, x: torch.Tensor, grad: bool) -> torch.Tensor:
        """preprocess() output (optionally augmented) -> (B, feat_dim) float32."""
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx, self._autocast():
            feats = self.net.encode_preprocessed(x)
        if grad and not self._grad_contract_checked:
            # If this trips, EmbeddingNet.encode breaks the graph internally
            # (no_grad/inference_mode, a numpy round-trip, or a
            # non-differentiable jit path, e.g. some CLIP torch.jit archives).
            assert (
                torch.is_tensor(feats) and feats.requires_grad
            ), "EmbeddingNet.encode returned a graph-less result under enable_grad"
            self._grad_contract_checked = True
        if not torch.is_tensor(feats):
            feats = torch.as_tensor(feats, device=self.device)
        return feats.float()

    def encode_single(self, obs_np) -> torch.Tensor:
        return self.featurize(self.preprocess(np.asarray(obs_np)[None]), grad=False)

    def check_augmentations(self, obs) -> None:
        """One real frame through preprocess -> augmentation(s) at startup,
        so an input contract violation (value range, channel count,
        non-square frame) fails now rather than at the first update after
        learning_starts. This is also where the one-time range check (and
        random_overlay's pool load) runs."""
        x = None
        for module in (self.aug, self.strong):
            if module is not None:
                x = self.preprocess(np.asarray(obs)[None]) if x is None else x
                with torch.no_grad():
                    module(x)


# ------------------------------------------------------------------------------
# Encoder optimizer and aux losses
# ------------------------------------------------------------------------------

class EncoderOptim:
    """The encoder's own optimizer (encoder.lr, much lower than the heads'),
    its aux losses, and the drift metric. Inert when the encoder doesn't
    train."""

    def __init__(self, cfg, enc, net, device):
        self.cfg = cfg
        self.net = net
        self.optimizer, self.theta0, self.groups, self.aux_terms = None, None, [], []
        if enc.trains:
            self.aux_terms = build_aux_losses(enc.aux_specs, net)
            for t in self.aux_terms:
                t.loss.to(device)
            # Learnable heads owned by aux losses train alongside the encoder.
            self.groups = encoder_param_groups(net, self.aux_terms, cfg.encoder.get("aux_lr"))
            # Separate, much lower LR: at the head LRs a resnet18's weight sums
            # drift ~3% in 50 gradient steps (measured) -- far too fast for a
            # pretrained representation you want to adapt, not destroy.
            self.optimizer = optim.Adam(
                self.groups, lr=cfg.encoder.lr, betas=tuple(cfg.encoder.betas)
            )
            # Kept on CPU: only read for the drift metric at log time, and a
            # GPU copy would double the encoder's memory (l2sp keeps its own
            # anchor). Backbone only: a trainable head's drift from its random
            # init would dominate the metric and make it incomparable across
            # routings. A two-stream encoder: its trainable stream
            # (backbone_parameters), not the frozen and momentum copies.
            self.theta0 = {
                n: p.detach().cpu().clone() for n, p in backbone_parameters(net)
            }
            print(f"Encoder trains: grads={enc.grads}  aux={enc.aux_names}  lr={cfg.encoder.lr}")
        self.aux_grad_clean, self.aux_grad_aug = aux_grad_views(self.aux_terms)
        # Replay sample ids (episode, step) for losses that mask negatives
        # from the same stretch of an episode (moco/poe_moco neg_window).
        self.needs_sample_ids = any(getattr(t.loss, "needs_sample_ids", False) for t in self.aux_terms)

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def step(self) -> float:
        """Clip (encoder.grad_clip, the encoder and the aux losses' own
        parameters separately; null = no clipping) and step; returns the
        encoder's pre-clip grad norm."""
        gnorm = clip_encoder_grads(self.groups, self.cfg.encoder.grad_clip)
        self.optimizer.step()
        return gnorm

    def state_dict(self) -> dict:
        """For a resumed run (src/rl/resume.py): the optimizer, the drift
        anchor and the aux losses' own state (EMA targets, learnable heads)."""
        if self.optimizer is None:
            return {}
        return {"optimizer": self.optimizer.state_dict(), "theta0": self.theta0,
                "aux": {t.name: t.loss.state_dict() for t in self.aux_terms}}

    def load_state_dict(self, state: dict) -> None:
        if self.optimizer is None:
            return
        self.optimizer.load_state_dict(state["optimizer"])
        self.theta0 = state["theta0"]
        for t in self.aux_terms:
            t.loss.load_state_dict(state["aux"][t.name])

    def drift(self) -> float:
        with torch.no_grad():
            return float(
                sum(
                    ((p.detach().cpu() - self.theta0[n]) ** 2).sum()
                    for n, p in backbone_parameters(self.net)
                ).sqrt()
            )


def collapse_feats(net, feats: torch.Tensor) -> torch.Tensor:
    """The features CollapseMonitor tracks: a two-stream encoder's
    trainable half (the frozen half would dilute embedding_std)."""
    sl = getattr(net, "trainable_slice", None)
    return feats if sl is None else feats[:, sl]


def encode_replay_batch(E: Encoding, stack: EncoderStack, enc, eo: "EncoderOptim",
                        b_obs, b_next_obs, task_grad: bool, sample_ids=None):
    """Pixel path: one augmentation draw per update, routed by
    augmentation.stage (src/views.py). Returns (views, next_feats,
    feats_strong):
      views         task view features (views.feats_task, with gradient iff
                    task_grad) and what the aux losses read
      next_feats    next_obs in the task's view, with its own independent
                    draw (DrQ-v2 augments obs and next_obs separately); no
                    target encoder: the live encoder under no_grad
      feats_strong  augmentation.strong on top of the task view (critic loss
                    only), or None
    sample_ids: the batch's (episode, step) ids from rb.sample(with_ids=True),
    passed on to the aux losses (views.aux.sample_ids) when one needs them.
    """
    from src.views import encode_views
    views = encode_views(
        E.featurize,
        stack.net,
        E.preprocess(b_obs),
        E.augment if stack.aug is not None else None,
        task_aug=enc.task_aug,
        task_grad=task_grad,
        aux_needs_clean=enc.aux_needs_clean,
        aux_needs_aug=enc.aux_needs_aug,
        aux_grad_clean=eo.aux_grad_clean,
        aux_grad_aug=eo.aux_grad_aug,
        aux_views=enc.aux_views,
        views_aug=enc.views_aug,
        autocast=E._autocast,
    )
    if eo.needs_sample_ids:
        if sample_ids is None:
            raise ValueError("an aux loss needs replay sample ids: rb.sample(..., with_ids=True)")
        views.aux.sample_ids = sample_ids
    x_next = E.preprocess(b_next_obs)
    if enc.task_aug:
        x_next = E.augment(x_next)
    next_feats = E.featurize(x_next, grad=False)
    feats_strong = None
    if stack.strong is not None:
        feats_strong = E.featurize(E.strong_augment(views.x_task), grad=task_grad)
    return views, next_feats, feats_strong


# ------------------------------------------------------------------------------
# Logging, wandb and checkpoints
# ------------------------------------------------------------------------------

def eval_episodes(cfg) -> tuple:
    """(n, seeds): how many evaluation episodes, and their reset seeds.
    env.n_episodes_test, when an env config sets it, overrides
    algo.n_episodes_test: an evaluation episode costs very different amounts
    in different envs (Craftium: up to 1000 slow steps). The seeds are the same
    at every evaluation and for every run with this seed: encoders compare on
    the same start states, and each training seed gets its own set."""
    n = int(cfg.env.get("n_episodes_test") or cfg.algo.n_episodes_test)
    return n, [int(s) for s in np.random.default_rng([cfg.seed, 1]).integers(2**31, size=n)]


def log_episode(info, step: int, wandb) -> None:
    ep = info.get("episode")
    if ep is None:
        return
    print(f"  step {step:>8,}  episodic_return={float(ep['r']):8.1f}")
    if wandb is not None:
        wandb.log(
            {
                "charts/episodic_return": float(ep["r"]),
                "charts/episodic_length": int(ep["l"]),
                "global_step": step,
            },
            step=step,
        )


def log_eval(stats: dict, step: int, wandb, prefix: str = "eval", label: str = "EVAL") -> None:
    """prefix: the wandb section (train_discrete.py's epsilon-greedy
    evaluation logs under eval_eps/)."""
    print(
        f"  step {step:>8,}  {label} return={stats['return_mean']:.2f}"
        f"±{stats['return_std']:.2f}"
        + (f"  success={stats['success_rate']:.2%}" if "success_rate" in stats else "")
    )
    if wandb is not None:
        log = {
            f"{prefix}/mean_reward": stats["return_mean"],
            f"{prefix}/std_reward": stats["return_std"],
            "global_step": step,
        }
        if "success_rate" in stats:
            log[f"{prefix}/success_rate"] = stats["success_rate"]
        wandb.log(log, step=step)


def encoder_log(enc, stack: EncoderStack, eo: "EncoderOptim", collapse, enc_gnorm_critic: float,
                enc_gnorm_actor: float, aux_total, aux_values) -> dict:
    """The encoder's wandb metrics for one log step (same keys in every
    script)."""
    log = {}
    if enc.bn_adapt:
        log["train/bn_stat_drift"] = stack.net.bn_stat_drift(stack.bn_ref)
    if enc.trains:
        log["train/encoder_grad_norm_critic"] = enc_gnorm_critic
        log["train/encoder_grad_norm_actor"] = enc_gnorm_actor
        log["train/encoder_drift_l2"] = eo.drift()
        log["train/embedding_std"] = collapse.current
        log["train/embedding_std_ratio"] = collapse.ratio
        if aux_total is not None:
            log["train/aux_loss"] = aux_total.item()
            for name, value in aux_values.items():
                log[f"train/aux/{name}"] = value
    return log

def embedding_tag(cfg, net) -> str:
    """The encoder's part of a run name: its name, cut layer, head and frame
    stack, and -scratch for random weights (embedding.pretrained=false with
    no checkpoint), so a control doesn't share a pretrained run's name."""
    tag = cfg.embedding.get("name") or "state"
    if cfg.embedding.get("pretrained", True) is False and not cfg.embedding.get("checkpoint"):
        tag += "-scratch"
    layer = cfg.embedding.get("layer")
    if layer is not None:
        tag += f"-L{layer}" if isinstance(layer, int) else f"-{layer}"
    if cfg.embedding.get("head") is not None:
        tag += f"-{cfg.embedding.head}"
    if net is not None and net.frame_stack > 1:
        tag += f"-fs{net.frame_stack}{net.frame_fusion}"
    if cfg.embedding.get("two_stream", False):
        tag += "-2s"
    return tag


def init_wandb(cfg, algo: str, enc, stack: EncoderStack, run_id=None):
    """Start the wandb run (after the encoder is built: the buffer decision
    can still change there, and the run name and logged config should
    describe the run that actually happens). Returns the wandb module, or
    None when wandb is off. Run names are labels only; charts are keyed by
    the logged metric names, which stay fixed for continuity."""
    if not cfg.wandb.enabled:
        return None
    if (cfg.get("timing") or {}).get("benchmark_steps"):
        print("wandb: off in benchmark mode (the measurements go to stdout and timing_benchmark.json)")
        return None
    import wandb

    net = stack.net
    emb_tag = embedding_tag(cfg, net)
    tags = ""
    if enc.trains:
        tags += "_ft-" + "-".join([enc.grads] + enc.aux_names)
        if not isinstance(enc.trainable, str):          # a module selection (head-only runs keep their names)
            tags += "_train-" + "+".join(enc.trainable)
    if enc.bn_adapt:
        tags += "_bnadapt"
    if enc.aug_name is not None:
        tags += f"_aug-{enc.aug_name}" + (f"-{enc.aug_stage}" if enc.aug_stage != "rl" else "")
    if enc.strong_name is not None:
        tags += f"_strong-{enc.strong_name}"
    if (stack.pixels_in_buffer and not enc.trains and enc.aug_name is None
            and enc.strong_name is None and not enc.bn_adapt):
        tags += "_slowfrozen"
    run_name = cfg.wandb.run_name or f"{algo}_{cfg.env.name}_{emb_tag}{tags}_s{cfg.seed}"

    config = OmegaConf.to_container(cfg, resolve=True)
    config["buffer_obs_resolved"] = "pixels" if stack.pixels_in_buffer else "features"
    config["buffer_obs_reason"] = stack.buffer_reason
    if net is not None:
        config["encoder_trainable_params"] = sum(p.numel() for p in net.parameters() if p.requires_grad)
    if net is not None and net.build_warnings:
        # Printed during construction, before wandb started; log them so a
        # reloaded encoder built differently is visible in the run too.
        config["encoder_build_warnings"] = net.build_warnings
    # A resumed run (src/rl/resume.py) continues its W&B run: same id.
    wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=run_name,
        mode=cfg.wandb.get("mode", "online"),
        config=config,
        save_code=True,
        **({"id": run_id, "resume": "allow"} if run_id else {}),
    )
    print(f"wandb run: {wandb.run.url}")
    return wandb


def encoder_record(cfg, net) -> dict:
    """An encoder as saved: weights plus how it was built, so a reload with a
    different layer/head/preprocess/frame size is flagged
    (EmbeddingNet._load_checkpoint). Used as best_encoder.pt, and merged
    into final_checkpoint.pt. A two-stream encoder saves its trainable
    stream (theta_ft) as a plain encoder, which loads as
    embedding=custom_checkpoint; theta_0 is rebuilt from `embedding`
    (reload both with ++embedding.two_stream=true
    ++embedding.second_checkpoint=<this file>)."""
    two_stream = hasattr(net, "trainable_state_dict")
    record = {
        "encoder": net.trainable_state_dict() if two_stream else net.state_dict(),
        "embedding": OmegaConf.to_container(cfg.embedding, resolve=True),
        "input_size": net.input_size,
    }
    if two_stream:
        record["two_stream"] = True
    return record


def buffer_options(algo_cfg, pixels_in_buffer: bool) -> dict:
    """ReplayBuffer storage options from algo.buffer_* (compression applies
    to pixel buffers only: feature vectors barely compress; disk storage
    applies to any buffer)."""
    compression = str(algo_cfg.get("buffer_compression") or "none")
    if compression != "none" and not pixels_in_buffer:
        print(f"Note: algo.buffer_compression={compression} ignored: the buffer stores features, not pixels")
        compression = "none"
    storage = str(algo_cfg.get("buffer_storage") or "ram")
    opts = {}
    if storage != "ram":
        opts.update(storage=storage, storage_dir=algo_cfg.get("buffer_dir"))
    if compression != "none":
        opts.update(compression=compression, compression_level=algo_cfg.get("buffer_compression_level"),
                    max_gb=algo_cfg.get("buffer_max_gb"))
    if opts:      # threads that read/decompress sampled batches in the background
        opts["decode_threads"] = int(algo_cfg.get("buffer_decode_threads") or 8)
    return opts


def buffer_status(rb):
    """(stdout fragment, wandb metrics): the process's resident memory (and
    its anon/file split), the job's cgroup memory (what the OOM killer
    counts, page cache included), the mean time per sample()/add() since the
    last report, and a compressed or disk buffer's size -- side by side, so
    memory that grows faster than the buffer, or a slow buffer, shows up in
    the run itself."""
    from src.rl.buffer import cgroup_memory_gb, process_memory_gb, rss_gb
    rss, parts, cg = rss_gb(), process_memory_gb(), cgroup_memory_gb()
    t = rb.timings() if hasattr(rb, "timings") else {}
    text = f"  rss={rss:.1f}GB"
    metrics = {"charts/rss_gb": rss, "charts/rss_anon_gb": parts["rss_anon"],
               "charts/rss_file_gb": parts["rss_file"], "charts/cgroup_mem_gb": cg}
    if t:
        text += f"  sample={t['sample_ms']:.1f}ms"
        metrics.update({"charts/sample_ms": t["sample_ms"], "charts/add_ms": t["add_ms"]})
    if getattr(rb, "compression", "none") != "none":
        gb, ratio = rb.stored_bytes / 1e9, rb.compression_ratio()
        text = f"  buffer={gb:.1f}GB({ratio:.1f}x)" + text
        metrics.update({"charts/buffer_gb": gb, "charts/buffer_compression_ratio": ratio,
                        "charts/buffer_size": len(rb),
                        # arena bytes ever written: the buffer's actual memory (or disk)
                        "charts/buffer_arena_gb": rb.high_water / 1e9})
    if getattr(rb, "storage", "ram") == "disk":
        written = rb.high_water if rb.compression != "none" else len(rb) * rb._raw_frame_bytes
        text += f"  disk={written / 1e9:.1f}GB"
        metrics["charts/buffer_disk_gb"] = written / 1e9
    return text, metrics
