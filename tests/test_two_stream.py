"""Two-stream encoder (src/two_stream.py) and poe_moco (src/losses.py):
shared trunk vs full copy, gradient routing, saving and reloading, config
validation, and poe_moco's equivalence to MoCo at alpha=0."""

import copy
import types
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.embeddings import EmbeddingNet
from src.losses import (AuxBatch, AuxTerm, MoCo, PoEMoCo, build_aux_losses, clip_encoder_grads,
                        encoder_param_groups)
from src.two_stream import TwoStreamEncoder

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")
SAC_GRADS = ("none", "critic", "actor", "both")
PRE = {"resize": None, "crop": None, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}


def _resnet(seed=0, **kw):
    torch.manual_seed(seed)
    return EmbeddingNet("resnet18", pretrained=False, disable_cuda=True, input_size=32, preprocess=PRE, **kw).eval()


def _vit(seed=0, **kw):
    torch.manual_seed(seed)
    return EmbeddingNet("vit_s16", pretrained=False, disable_cuda=True, **kw).eval()


def _record(path, net, **embedding):
    torch.save({"encoder": net.state_dict(), "input_size": net.input_size,
                "embedding": {"name": net.embedding_name, "arch": net.arch, **embedding}}, path)
    return str(path)


def _x(net, n=3, seed=5):
    torch.manual_seed(seed)
    return torch.rand(n, *net.in_shape)


def _perturb(params, seed=9):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in params:
            p.add_(0.05 * torch.randn(p.shape, generator=g))


# ---- the encoder --------------------------------------------------------------

def _fc_resnet(tmp_path, frame_stack):
    src = _resnet(head="fc", head_dim=16, frame_stack=frame_stack)
    path = _record(tmp_path / "fc.pt", src, head="fc", head_dim=16, preprocess=PRE, frame_stack=frame_stack)
    return lambda: EmbeddingNet("resnet18", pretrained=False, disable_cuda=True, input_size=32, preprocess=PRE,
                                head="fc", head_dim=16, frame_stack=frame_stack, checkpoint=path).eval()


CASES = {
    "resnet-layer4": (lambda fs, _: _resnet(frame_stack=fs), ("layer4",)),
    "resnet-two-blocks": (lambda fs, _: _resnet(frame_stack=fs), ("layer3.1", "layer4.1")),
    "vit-last-blocks": (lambda fs, _: _vit(frame_stack=fs), ("blocks.10", "blocks.11")),
    "resnet-fc-head": (lambda fs, tmp: _fc_resnet(tmp, fs)(), ("layer4.1", "head")),
}


@pytest.mark.parametrize("frame_stack", [1, 3])
@pytest.mark.parametrize("case", list(CASES))
def test_shared_trunk_gives_each_streams_own_output(tmp_path, case, frame_stack):
    build, trainable = CASES[case]
    base = build(frame_stack, tmp_path)
    reference = copy.deepcopy(base)
    ts = TwoStreamEncoder(base, trainable=trainable)
    assert ts.shared and ts.out_size == 2 * ts.stream_dim == 2 * reference.out_size
    x = _x(ts, n=2)
    d = ts.stream_dim
    with torch.no_grad():
        out = ts.encode_preprocessed(x)
        assert torch.allclose(out[:, :d], out[:, d:])                    # identical streams at init
        _perturb(ts.branch_parameters("trainable"))
        out = ts.encode_preprocessed(x)
    # theta_ft alone, as a plain encoder from its saved state: the full-copy equivalent.
    theta_ft = copy.deepcopy(reference)
    theta_ft.load_state_dict(ts.trainable_state_dict())
    with torch.no_grad():
        assert torch.allclose(out[:, :d], reference.encode_preprocessed(x), atol=1e-5)
        assert torch.allclose(out[:, d:], theta_ft.encode_preprocessed(x), atol=1e-5)
        assert not torch.allclose(out[:, :d], out[:, d:])


def test_an_encoder_built_in_train_mode_passes_the_check_and_keeps_its_statistics():
    # The RL scripts build with train=True and call eval() after: the
    # construction check must run on running statistics and change none.
    torch.manual_seed(0)
    base = EmbeddingNet("resnet18", pretrained=False, train=True, disable_cuda=True, input_size=32,
                        preprocess=PRE, frame_stack=3)
    assert base.embedding.training
    stats = {n: b.clone() for n, b in base.named_buffers()}
    ts = TwoStreamEncoder(base, trainable=("layer4.1",))
    assert all(torch.equal(b, stats[n]) for n, b in ts.net.named_buffers() if ".streams." not in n)


def test_the_trunk_runs_once_per_encode():
    ts = TwoStreamEncoder(_resnet(frame_stack=3), trainable=("layer4",))
    calls = []
    ts.net.embedding.conv1.register_forward_hook(lambda m, i, o: calls.append(o.shape[0]))
    ts.encode_preprocessed(_x(ts, n=2))
    assert calls == [6]                     # 2 samples x 3 frames, once


def test_only_the_trainable_stream_gets_gradient_and_moves():
    ts = TwoStreamEncoder(_resnet(), trainable=("layer4",))
    trained = {n for n, p in ts.named_parameters() if p.requires_grad}
    assert trained and all(".streams.trainable." in n for n in trained)
    groups = encoder_param_groups(ts, [])
    opt = torch.optim.Adam(groups, lr=1e-2)
    before = {n: p.detach().clone() for n, p in ts.named_parameters()}
    ts.encode_preprocessed(_x(ts)).sum().backward()
    assert {n for n, p in ts.named_parameters() if p.grad is not None} == trained
    clip_encoder_grads(groups, 10.0)
    opt.step()
    moved = {n for n, p in ts.named_parameters() if not torch.equal(p, before[n])}
    assert moved and moved <= trained


def test_backward_skips_the_frozen_copies():
    # Two trained modules: the second one's frozen copy reads a slice of a
    # tensor that requires grad (the trainable rows sit next to it).
    ts = TwoStreamEncoder(_resnet(), trainable=("layer3.1", "layer4.1"))
    fired = []
    ts.net.embedding.layer4[1].streams.frozen.register_full_backward_hook(lambda *a: fired.append(1))
    ts.encode_preprocessed(_x(ts)).sum().backward()
    assert not fired
    assert all(p.grad is not None for p in ts.branch_parameters("trainable"))


def test_the_frozen_stream_stays_in_eval_mode():
    ts = TwoStreamEncoder(_resnet(), trainable=("layer4",))
    ts.train()
    assert ts.training and not ts.net.embedding.training and not ts.net.embedding.conv1.training
    assert ts.net.embedding.layer4.streams.trainable.training
    assert not ts.net.embedding.layer4.streams.frozen.training
    ts.eval()
    assert not any(m.training for m in ts.modules())


def _encoder_optim(ts, aux):
    from src.rl.common import EncoderOptim
    cfg = OmegaConf.create({"encoder": {"lr": 1e-3, "betas": [0.9, 0.999], "aux_lr": None, "grad_clip": 10.0}})
    enc = types.SimpleNamespace(trains=True, aux_specs=aux, grads="critic", aux_names=[s["name"] for s in aux])
    return EncoderOptim(cfg, enc, ts, "cpu")


def test_drift_and_l2sp_ignore_the_momentum_copy():
    ts = TwoStreamEncoder(_resnet(), trainable=("layer4",))
    eo = _encoder_optim(ts, [{"name": "poe_moco", "weight": 1.0, "dim": 8, "queue_size": 16},
                             {"name": "l2sp", "weight": 1.0}])
    l2sp = eo.aux_terms[1].loss
    assert eo.drift() == 0.0 and float(l2sp(AuxBatch(encoder=ts))) == 0.0
    assert not [n for n in eo.theta0 if ".streams.frozen." in n or ".streams.ema." in n]
    assert any(".streams.trainable." in n for n in eo.theta0)
    _perturb(ts.branch_parameters("ema"))
    assert eo.drift() == 0.0 and float(l2sp(AuxBatch(encoder=ts))) == 0.0
    _perturb(ts.branch_parameters("trainable"))
    assert eo.drift() > 0 and float(l2sp(AuxBatch(encoder=ts))) > 0


def test_theta_ft_saves_as_a_plain_encoder_and_both_streams_reload(tmp_path):
    from src.rl.common import encoder_record
    ts = TwoStreamEncoder(_resnet(), trainable=("layer4",))
    _perturb(ts.branch_parameters("trainable"))
    cfg = OmegaConf.create({"embedding": {"name": "resnet18", "arch": "resnet18", "preprocess": PRE,
                                          "two_stream": True}})
    rec = encoder_record(cfg, ts)
    assert rec["two_stream"] and not [k for k in rec["encoder"] if "streams" in k]
    torch.save(rec, tmp_path / "best_encoder.pt")
    x = _x(ts)
    with torch.no_grad():
        expected = ts.encode_preprocessed(x)
        theta_ft = EmbeddingNet("resnet18", pretrained=False, disable_cuda=True, input_size=32, preprocess=PRE,
                                checkpoint=str(tmp_path / "best_encoder.pt")).eval()
        assert torch.allclose(theta_ft.encode_preprocessed(x), expected[:, ts.stream_dim:], atol=1e-5)
        both = TwoStreamEncoder(_resnet(), trainable="none", second_checkpoint=str(tmp_path / "best_encoder.pt"))
        assert not both.shared and not any(p.requires_grad for p in both.parameters())
        assert torch.allclose(both.encode_preprocessed(x), expected, atol=1e-5)


def test_resume_round_trip_restores_the_outputs():
    ts = TwoStreamEncoder(_resnet(), trainable=("layer4",))
    ts.add_branch("ema")
    _perturb(ts.branch_parameters("trainable"))
    _perturb(ts.branch_parameters("ema"), seed=3)
    again = TwoStreamEncoder(_resnet(), trainable=("layer4",))
    again.add_branch("ema")
    again.load_state_dict(ts.state_dict())
    x = _x(ts)
    with torch.no_grad():
        for branches in (("frozen", "trainable"), ("frozen", "ema")):
            assert torch.equal(again.encode_branches(x, branches), ts.encode_branches(x, branches))


def test_full_copy_for_a_whole_encoder():
    ts = TwoStreamEncoder(_resnet(), trainable="all")
    assert not ts.shared
    trained = {n for n, p in ts.named_parameters() if p.requires_grad}
    assert trained and all(n.startswith("copies.trainable.") for n in trained)


def test_a_random_head_or_a_differently_built_second_stream_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="random head"):
        TwoStreamEncoder(_resnet(head="linear", head_dim=16), trainable=("layer4", "head"))
    path = _record(tmp_path / "other.pt", _resnet(head="fc", head_dim=16), head="fc", head_dim=16, preprocess=PRE)
    with pytest.raises(ValueError, match="built differently"):
        TwoStreamEncoder(_resnet(), trainable="none", second_checkpoint=path)
    with pytest.raises(ValueError, match="same encoder"):
        TwoStreamEncoder(_resnet(), trainable="none")
    TwoStreamEncoder(_resnet(), trainable="none", identical_ok=True)


# ---- config -----------------------------------------------------------------------

def _settings(*overrides):
    from src.encoder_config import encoder_settings
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config_sac", overrides=["embedding=resnet18", *overrides])
    return encoder_settings(cfg, valid_grads=SAC_GRADS), cfg


POE = "encoder.aux=[{name:poe_moco,weight:1.0}]"
AUG = ("augmentation=random_shift", "augmentation.stage=both")


@pytest.mark.parametrize("overrides, match", [
    (["++embedding.two_stream=true", "encoder.aux=[{name:moco,weight:1.0}]", *AUG], "Use poe_moco"),
    (["++embedding.two_stream=true", "encoder.aux=[{name:aug_consistency,weight:1.0}]", *AUG], "not supported"),
    (["encoder.grads=critic", POE, *AUG], "needs two streams"),
    (["++embedding.two_stream=true"], "same encoder"),
    (["++embedding.two_stream=true", "encoder.grads=critic", "encoder.bn=adapt"], "bn=adapt"),
    (["++embedding.two_stream=true", "++embedding.second_checkpoint=/no/such/file.pt"], "no file"),
    (["++embedding.second_checkpoint=/x.pt"], "two_stream"),
])
def test_config_rejects(overrides, match):
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        _settings(*overrides)


def test_config_accepts_the_arms():
    s, _ = _settings("++embedding.two_stream=true", "encoder.grads=critic", "encoder.trainable=[layer4]", POE, *AUG)
    assert s.trains and s.aux_names == ["poe_moco"]
    s, _ = _settings("++embedding.two_stream=true", "++embedding.allow_identical_streams=true")
    assert not s.trains


def test_bc_and_discrete_reject_two_streams_and_neg_window_at_startup():
    from src.encoder_config import reject_unsupported
    _, two = _settings("++embedding.two_stream=true", "encoder.grads=critic")
    _, windowed = _settings("encoder.grads=critic", "encoder.aux=[{name:moco,weight:1.0,neg_window:2}]", *AUG)
    _, plain = _settings("encoder.grads=critic", "encoder.aux=[{name:moco,weight:1.0}]", *AUG)
    for script in ("train_bc.py", "train_discrete.py"):
        with pytest.raises(ValueError, match="two_stream"):
            reject_unsupported(two, script)
        with pytest.raises(ValueError, match="neg_window"):
            reject_unsupported(windowed, script)
        reject_unsupported(plain, script)


def test_run_names_mark_two_streams():
    from src.rl.common import embedding_tag
    _, cfg = _settings("++embedding.two_stream=true", "encoder.grads=critic")
    assert embedding_tag(cfg, None).endswith("-2s")


# ---- poe_moco ---------------------------------------------------------------------

def _views(ts, n=4, seed=11):
    torch.manual_seed(seed)
    return torch.rand(n, *ts.in_shape), torch.rand(n, *ts.in_shape)


def _poe_batch(ts, x_q, x_k, ids=None, autocast=None):
    return AuxBatch(encoder=ts, obs_aug=x_q, feats_aug=ts.encode_preprocessed(x_q), views=[x_q, x_k],
                    sample_ids=ids, autocast=autocast)


IDS = torch.tensor([[0, 1], [0, 5], [1, 2], [2, 0]])


@pytest.mark.parametrize("neg_window", [None, 0])
def test_alpha_zero_is_moco_on_the_trainable_stream_with_clipping(neg_window):
    kw = dict(dim=8, queue_size=16, neg_window=neg_window)
    plain = _resnet()
    plain.set_trainable(["layer4"])
    ts = TwoStreamEncoder(_resnet(), trainable=("layer4",))
    moco = MoCo(plain, **kw)
    poe = PoEMoCo(ts, alpha=0.0, **kw)
    poe.head.load_state_dict(moco.head.state_dict())
    poe.key_head.load_state_dict(moco.key_head.state_dict())
    poe.queue_s.copy_(moco.queue)
    if neg_window is not None:            # some queue columns from this batch's own samples
        for q in (moco.queue_ids, poe.queue_ids):
            q[:, :4] = IDS.T
    x_q, x_k = _views(ts)
    ids = IDS if neg_window is not None else None
    torch.manual_seed(3)
    loss_m, m_m = moco(AuxBatch(encoder=plain, views=[x_q, x_k], sample_ids=ids))
    torch.manual_seed(3)
    loss_s, loss_w, m_p = poe.losses(_poe_batch(ts, x_q, x_k, ids))
    assert torch.allclose(loss_s, loss_m, atol=1e-5) and torch.equal(m_p["acc1_strong"], m_m["acc1"])
    assert torch.allclose(poe.queue_s, moco.queue, atol=1e-5)
    if neg_window is not None:
        assert torch.equal(m_p["masked_frac"], m_m["masked_frac"]) and m_m["masked_frac"] > 0
    # Clipping per group, one binding limit: the weak head mustn't change head's.
    loss_m.backward()
    (loss_s + loss_w).backward()
    for limit in (10.0, 1e-3):
        g_m = encoder_param_groups(plain, [AuxTerm("moco", 1.0, moco)])
        g_p = encoder_param_groups(ts, [AuxTerm("poe_moco", 1.0, poe)])
        assert len(g_p) == len(g_m) + 1
        clip_encoder_grads(g_m, limit)
        clip_encoder_grads(g_p, limit)
        for a, b in zip(moco.head.parameters(), poe.head.parameters()):
            assert torch.allclose(a.grad, b.grad, atol=1e-6)
        for a, b in zip(plain.embedding.layer4.parameters(), ts.net.embedding.layer4.streams.trainable.parameters()):
            assert torch.allclose(a.grad, b.grad, atol=1e-6)


def test_no_gradient_crosses_between_the_experts():
    ts = TwoStreamEncoder(_resnet(), trainable=("layer4",))
    poe = PoEMoCo(ts, dim=8, queue_size=16, alpha=1.0)
    loss_s, loss_w, _ = poe.losses(_poe_batch(ts, *_views(ts)))
    strong = list(poe.head.parameters()) + ts.branch_parameters("trainable")
    frozen = ts.branch_parameters("frozen") + ts.branch_parameters("ema")
    weak = list(poe.weak_head.parameters())
    g = torch.autograd.grad(loss_s, strong + weak, allow_unused=True)
    assert all(x is None for x in g[len(strong):]) and any(x is not None for x in g[:len(strong)])
    g = torch.autograd.grad(loss_w, strong + weak, allow_unused=True)
    assert all(x is None for x in g[:len(strong)]) and all(x is not None for x in g[len(strong):])
    assert not any(p.requires_grad for p in frozen)


def test_both_queues_hold_the_same_samples_and_eval_changes_nothing():
    ts = TwoStreamEncoder(_resnet(), trainable=("layer4",))
    poe = PoEMoCo(ts, dim=8, queue_size=16, neg_window=1)
    poe.queue_ptr.fill_(14)                                     # the batch wraps around the queue
    x_q, x_k = _views(ts)
    with torch.no_grad():
        poe(_poe_batch(ts, x_q, x_k, IDS))
        d = ts.stream_dim
        f = ts.encode_branches(x_k, ("frozen", "ema"))
        k = torch.nn.functional.normalize(poe.key_head(f[:, d:]), dim=1)
        kw = torch.nn.functional.normalize(poe.weak_key_head(f[:, :d]), dim=1)
    cols = torch.tensor([14, 15, 0, 1])
    assert int(poe.queue_ptr) == 2
    assert torch.allclose(poe.queue_s[:, cols].T, k, atol=1e-5)
    assert torch.allclose(poe.queue_w[:, cols].T, kw, atol=1e-5)
    assert torch.equal(poe.queue_ids[:, cols].T, IDS)
    state = copy.deepcopy(poe.state_dict()), [p.clone() for p in ts.branch_parameters("ema")]
    poe.eval()
    with torch.no_grad():
        poe(_poe_batch(ts, x_q, x_k, IDS))
    assert all(torch.equal(a, b) for a, b in zip(poe.state_dict().values(), state[0].values()))
    assert all(torch.equal(a, b) for a, b in zip(ts.branch_parameters("ema"), state[1]))


def test_the_query_must_be_the_task_views_encode():
    ts = TwoStreamEncoder(_resnet(), trainable=("layer4",))
    poe = PoEMoCo(ts, dim=8, queue_size=16)
    x_q, x_k = _views(ts)
    batch = _poe_batch(ts, x_q, x_k)
    batch.views = [x_q.clone(), x_k]
    with pytest.raises(ValueError, match="feats_aug"):
        poe(batch)


def test_poe_moco_needs_two_streams_and_metrics_start_sensibly():
    with pytest.raises(ValueError, match="two-stream"):
        PoEMoCo(_resnet(), dim=8, queue_size=16)
    ts = TwoStreamEncoder(_resnet(), trainable=("layer4",))
    (term,) = build_aux_losses([{"name": "poe_moco", "weight": 1.0, "dim": 8, "queue_size": 16}], ts)
    _, m = term.loss(_poe_batch(ts, *_views(ts)))
    assert set(m) == {"acc1", "acc1_strong", "acc1_weak", "loss_strong", "loss_weak", "stream_cos"}
    assert float(m["stream_cos"]) == pytest.approx(1.0, abs=1e-5)


def test_poe_moco_runs_in_the_callers_precision():
    ts = TwoStreamEncoder(_resnet(), trainable=("layer4",))
    poe = PoEMoCo(ts, dim=8, queue_size=16)
    seen = []
    ts.net.embedding.layer4.streams.ema.register_forward_hook(lambda m, i, o: seen.append(o.dtype))
    poe.head.register_forward_hook(lambda m, i, o: seen.append(o.dtype))
    x_q, x_k = _views(ts)
    poe(_poe_batch(ts, x_q, x_k, autocast=lambda: torch.autocast("cpu", dtype=torch.bfloat16)))
    assert seen and all(d == torch.bfloat16 for d in seen)
