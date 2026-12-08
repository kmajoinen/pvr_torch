"""Two-stream encoder (embedding.two_stream): the pretrained encoder theta_0,
frozen, next to a copy theta_ft that trains, with the agent seeing both
outputs side by side, [theta_0(o), theta_ft(o)]: side-tuning (Zhang et al.,
2020) with the frozen stream kept in the agent's input. poe_moco
(src/losses.py) adds a product-of-experts contrastive loss on top.

Two ways to hold the streams:

  shared trunk  (encoder.trainable = a module list, or head) one network.
                Each module that trains is replaced by a _BranchModule
                holding a copy per stream (frozen = the original module,
                trainable = a copy; poe_moco adds an ema copy); everything
                else is shared and frozen. One encode runs the shared trunk
                once: the first branch module reached doubles the batch
                (stream a's rows, then stream b's), later ones apply each
                stream's copy to its half, and the modules in between see
                both halves. Exact in eval mode, where every layer treats
                samples independently (BatchNorm on running statistics;
                encoder.bn=adapt is rejected), and checked at construction
                against the plain encoder.
  full copy     (encoder.trainable=all, or embedding.second_checkpoint) two
                whole networks; the second may differ from theta_0
                everywhere (a finished two-stream run's theta_ft, or the
                R3M weak-snapshot evaluation's PoE encoder).

The streams are named branches: frozen (theta_0) and trainable (theta_ft),
plus whatever add_branch() creates. encode_preprocessed() is
encode_branches(x, ('frozen', 'trainable')).
"""

import copy
import os
import re
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class _Ctx:
    """Per-encode state shared by all branch modules of one encoder."""

    def __init__(self):
        self.active: Tuple[str, str] = ("frozen", "trainable")
        self.split = False


class _BranchModule(nn.Module):
    """One trained module, as a copy per stream (`streams`). The first one
    reached in an encode doubles the batch; later ones split it in halves."""

    def __init__(self, module: nn.Module, ctx: _Ctx):
        super().__init__()
        self.streams = nn.ModuleDict({"frozen": module, "trainable": copy.deepcopy(module)})
        self._ctx = [ctx]           # in a list: a plain attribute, shared by deepcopy's memo

    def forward(self, x, *args, **kwargs):
        if any(torch.is_tensor(a) for a in args) or any(torch.is_tensor(v) for v in kwargs.values()):
            raise RuntimeError("two-stream shared trunk: a trained module takes extra tensor inputs, "
                               "which can't be split by stream; use encoder.trainable=all (full copy)")
        ctx = self._ctx[0]
        a, b = (self.streams[n] for n in ctx.active)
        if not ctx.split:
            ctx.split = True
            return torch.cat([a(x, *args, **kwargs), b(x, *args, **kwargs)])
        n = x.shape[0] // 2
        # Only the trainable copy needs a graph: the other half's input is
        # a slice of a tensor that requires grad (the trainable rows), so
        # without detaching, backward would run through the frozen copy too.
        xa = x[:n] if ctx.active[0] == "trainable" else x[:n].detach()
        xb = x[n:] if ctx.active[1] == "trainable" else x[n:].detach()
        return torch.cat([a(xa, *args, **kwargs), b(xb, *args, **kwargs)])


_OTHER_STREAM = re.compile(r"(^|\.)streams\.(?!trainable\.)[^.]+\.")
_TRAINABLE_STREAM = re.compile(r"(^|\.)streams\.trainable\.")


class TwoStreamEncoder(nn.Module):
    """[theta_0(x), theta_ft(x)] with the EmbeddingNet interface the RL code
    uses. `base` is theta_0 as built for the run; `trainable` is
    encoder.trainable ('none' for an evaluation-only encoder, which needs
    second_checkpoint or identical_ok)."""

    def __init__(self, base, trainable="all", second_checkpoint: Optional[str] = None,
                 identical_ok: bool = False):
        super().__init__()
        from src.truncation import TRAINABLE_HEADS
        if base.build_spec.get("head") in TRAINABLE_HEADS and not base.head_loaded:
            raise ValueError(
                f"embedding.two_stream: embedding.head={base.build_spec['head']} wasn't loaded from "
                f"{base.checkpoint!r}, so the frozen stream would keep a random head forever. Use an "
                "encoder saved with its head, or a parameter-free head.")
        if trainable == "none" and second_checkpoint is None and not identical_ok:
            raise ValueError("embedding.two_stream with a frozen encoder and no embedding.second_checkpoint: "
                             "both streams would be the same encoder")
        trainable = trainable if isinstance(trainable, str) else tuple(trainable)
        self.shared = second_checkpoint is None and trainable not in ("all", "none")
        self._mode = trainable
        self.trainable_modules = None
        self.net = base
        self.stream_dim = int(base.out_size)
        self.out_size = 2 * self.stream_dim
        self.trainable_slice = slice(self.stream_dim, self.out_size)
        self._ctx = [_Ctx()]
        if self.shared:
            self._build_shared(trainable)
            self.copies = nn.ModuleDict()
        else:
            second = copy.deepcopy(base)
            if second_checkpoint is not None:
                try:
                    second._load_checkpoint(second_checkpoint, strict_build=True)
                except ValueError as e:
                    raise ValueError(f"embedding.second_checkpoint: {e} (the first stream)") from e
                second.checkpoint = second_checkpoint
            self.copies = nn.ModuleDict({"trainable": second})
            if trainable != "none":
                print("Two-stream encoder: full copy (encoder.trainable=all or embedding.second_checkpoint): "
                      "every encode runs both networks whole")
        self.set_trainable(trainable)
        self.eval()

    # ---- construction -------------------------------------------------------------

    def _build_shared(self, trainable):
        net = self.net
        was_training = {m: m.training for m in net.modules()}
        net.eval()
        dummy = torch.rand(2, *net.in_shape, device=net.device)
        with torch.no_grad():
            reference = net.encode_preprocessed(dummy)
        net.set_trainable(trainable)                  # resolves and checks the module names
        names = ["head"] if trainable == "head" else list(net.trainable_modules)
        self.trainable_modules = (None if trainable == "head" else dict(net.trainable_modules))
        for qual in names:
            if qual == "head":
                net.head = _BranchModule(net.head, self._ctx[0])
                continue
            parent_name, _, leaf = qual.rpartition(".")
            parent = net.embedding.get_submodule(parent_name) if parent_name else net.embedding
            setattr(parent, leaf, _BranchModule(getattr(parent, leaf), self._ctx[0]))
        with torch.no_grad():                         # still in eval mode: running statistics
            out = self.encode_branches(dummy, ("frozen", "trainable"))
        for m, training in was_training.items():
            m.training = training
        for m in self._branch_modules():              # the copies take their module's mode
            for copy_ in m.streams.values():
                copy_.train(m.streams["frozen"].training)
        d = self.stream_dim
        # Relative to the output's size: loose enough for TF32 kernels that
        # differ by batch size, far below what a wrong split gives.
        scale = reference.norm() + 1e-6
        if out.shape != (2, 2 * d) or max((out[:, :d] - reference).norm() / scale,
                                          (out[:, d:] - reference).norm() / scale) > 1e-2:
            raise ValueError(
                f"embedding.two_stream: the shared trunk doesn't reproduce {net.embedding_name!r}'s output "
                "(its layers after the first trained module aren't batch-first, e.g. a sequence-first "
                "transformer). Use encoder.trainable=all for a full copy.")

    def _branch_modules(self) -> List[_BranchModule]:
        return [m for m in self.net.modules() if isinstance(m, _BranchModule)]

    def add_branch(self, name: str, copy_of: str = "trainable") -> None:
        """A frozen copy of stream `copy_of` (poe_moco's momentum key
        encoder): of the trained modules only, with the shared trunk."""
        if name in ("frozen", "trainable"):
            raise ValueError(f"branch {name!r} exists")
        if self.shared:
            for m in self._branch_modules():
                m.streams[name] = copy.deepcopy(m.streams[copy_of]).requires_grad_(False).eval()
        else:
            self.copies[name] = copy.deepcopy(self._stream(copy_of)).requires_grad_(False).eval()

    def branch_parameters(self, name: str) -> List[nn.Parameter]:
        """Stream `name`'s own parameters (its trained modules' copies in the
        shared trunk, the whole network in a full copy), in a fixed order."""
        if self.shared:
            return [p for m in self._branch_modules() for p in m.streams[name].parameters()]
        return list(self._stream(name).parameters())

    def _stream(self, name: str):
        return self.net if name == "frozen" else self.copies[name]

    # ---- encoding -----------------------------------------------------------------

    def encode_branches(self, x: torch.Tensor, branches: Sequence[str]) -> torch.Tensor:
        """preprocess() output -> (N, 2 * stream_dim): stream branches[0]'s
        features, then branches[1]'s."""
        a, b = branches
        if not self.shared:
            return torch.cat([self._stream(a).encode_preprocessed(x), self._stream(b).encode_preprocessed(x)], 1)
        ctx = self._ctx[0]
        ctx.active, ctx.split = (a, b), False
        try:
            out = self.net.encode_preprocessed(x)
        finally:
            ctx.split = False
        n = x.shape[0]
        if out.shape[0] != 2 * n:
            raise RuntimeError(f"two-stream encode returned {out.shape[0]} rows for {n} inputs")
        return torch.cat([out[:n], out[n:]], 1)

    def encode_preprocessed(self, x):
        return self.encode_branches(x, ("frozen", "trainable"))

    def preprocess(self, observation):
        return self.net.preprocess(observation)

    def normalize(self, x):
        return self.net.normalize(x)

    def encode(self, observation):
        return self.encode_preprocessed(self.preprocess(observation))

    def forward(self, observation):
        return self.encode(observation).detach().cpu().numpy()

    # ---- training state -----------------------------------------------------------

    def set_trainable(self, mode) -> None:
        """requires_grad on the trainable stream only. Shared trunk: the
        trained modules are fixed at construction, so `mode` must be that
        selection (or 'none')."""
        mode = mode if isinstance(mode, str) else tuple(mode)
        self.requires_grad_(False)
        if mode == "none":
            return
        if self.shared:
            if mode != self._mode:
                raise ValueError(f"two-stream encoder built for encoder.trainable={self._mode!r}, not {mode!r}")
            for m in self._branch_modules():
                m.streams["trainable"].requires_grad_(True)
        else:
            self.copies["trainable"].set_trainable(mode)
            self.trainable_modules = self.copies["trainable"].trainable_modules

    def train(self, mode: bool = True):
        """Only the trainable stream changes mode; the frozen stream, the
        shared trunk and other copies stay in eval mode."""
        self.training = mode
        for m in self.modules():
            m.training = False
        trainable = ([m.streams["trainable"] for m in self._branch_modules()] if self.shared
                     else [self.copies["trainable"]])
        for t in trainable:
            t.train(mode)
        self.training = mode
        return self

    def trainable_state_dict(self) -> dict:
        """theta_ft as a plain EmbeddingNet state dict (shared trunk plus the
        trainable copies under their original names): loads as
        embedding=custom_checkpoint."""
        if not self.shared:
            return self.copies["trainable"].state_dict()
        out = {}
        for k, v in self.net.state_dict().items():
            if _OTHER_STREAM.search(k):
                continue
            out[_TRAINABLE_STREAM.sub(r"\1", k)] = v
        return out

    # ---- EmbeddingNet attributes ----------------------------------------------------

    @property
    def embedding(self):
        """The backbone holding theta_ft's parameters (shared trunk: the
        branched network, with every copy; backbone_parameters() is
        theta_ft's alone)."""
        return self.net.embedding if self.shared else self.copies["trainable"].embedding

    def backbone_parameters(self):
        """theta_ft's backbone parameters (shared trunk + trainable copies),
        for l2sp and the drift metric (src/losses.py backbone_parameters)."""
        if not self.shared:
            return list(self.copies["trainable"].embedding.named_parameters())
        return [(n, p) for n, p in self.net.embedding.named_parameters() if not _OTHER_STREAM.search(n)]

    @property
    def head(self):
        h = self.net.head
        if isinstance(h, _BranchModule):
            return h.streams["trainable"]
        return h if self.shared else self.copies["trainable"].head

    @property
    def head_loaded(self):
        return self.net.head_loaded

    @property
    def build_spec(self):
        return {**self.net.build_spec, "two_stream": True}

    def __getattr__(self, name):
        if name in ("frame_stack", "frame_fusion", "input_size", "in_shape", "device", "embedding_name",
                    "arch", "checkpoint", "build_warnings", "layer"):
            return getattr(self._modules["net"], name)
        return super().__getattr__(name)

    def _trainable_net(self):
        return self.copies["trainable"] if not self.shared else self.net

    def has_batchnorm(self) -> bool:
        return self._trainable_net().has_batchnorm()

    def set_bn_train(self, train: bool) -> None:
        if train:
            raise ValueError("encoder.bn=adapt isn't supported with embedding.two_stream")

    def bn_stats(self):
        return self._trainable_net().bn_stats()

    def bn_stat_drift(self, reference) -> float:
        return self._trainable_net().bn_stat_drift(reference)


def build_embedding_net(cfg, trainable, embedding_name, **kwargs):
    """The run's encoder: EmbeddingNet(embedding_name, **kwargs), or a
    TwoStreamEncoder around it when embedding.two_stream is set. `trainable`
    is encoder.trainable, or 'none' for a frozen encoder."""
    from src import embeddings
    net = embeddings.EmbeddingNet(embedding_name, **kwargs)
    emb = cfg.embedding
    if not emb.get("two_stream", False):
        return net
    second = second_checkpoint_path(cfg)
    return TwoStreamEncoder(net, trainable=trainable, second_checkpoint=second,
                            identical_ok=bool(emb.get("allow_identical_streams", False)))


def second_checkpoint_path(cfg) -> Optional[str]:
    """embedding.second_checkpoint as an absolute path (relative to where the
    run was launched, as embedding.checkpoint), or None."""
    path = cfg.embedding.get("second_checkpoint")
    if path is None:
        return None
    from hydra.utils import to_absolute_path
    try:
        resolved = to_absolute_path(str(path))
    except ValueError:                       # outside a Hydra app
        resolved = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"embedding.second_checkpoint={path!r}: no file at {resolved}")
    return resolved
