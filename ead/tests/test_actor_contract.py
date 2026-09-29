"""Exercise actual upstream loss functions on CPU, without importing CUDA/Ray workers.

AST loading isolates the pure loss functions only. This is not a worker integration test.
"""
import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from ead.loss import common_topk


def load_core():
    path = Path(__file__).resolve().parents[2] / 'verl/trainer/ppo/core_algos.py'
    tree = ast.parse(path.read_text())
    selected = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
                               and node.name in ('agg_loss', 'compute_self_distillation_loss')], type_ignores=[])
    masked_sum = lambda values, mask, **kwargs: (values * mask).sum(**kwargs)
    env = {'torch': torch, 'F': F, 'Any': Any, 'Optional': Optional,
           'verl_F': SimpleNamespace(masked_sum=masked_sum, masked_mean=lambda v, m: masked_sum(v, m) / m.sum())}
    exec(compile(selected, str(path), 'exec'), env)
    return env


def test_zero_gate_does_not_remove_denominator():
    core = load_core()
    loss = core['agg_loss'](torch.tensor([[2., 0.]]), torch.ones(1, 2), 'seq-mean-token-mean')
    torch.testing.assert_close(loss, torch.tensor(1.))


def test_only_student_receives_js_gradient():
    core = load_core()
    torch.manual_seed(2)
    p = torch.zeros(2, 4, 107, requires_grad=True)
    q = (torch.randn(2, 4, 107) * .05).requires_grad_()
    n = (-q.detach()).requires_grad_()
    lp, lq, ln, _ = common_topk(p, q, n, 100)
    cfg = OmegaConf.create(dict(ead_enabled=True, full_logit_distillation=True, distillation_topk=100,
                               distillation_add_tail=True, alpha=.5, is_clip=2.))
    sampled = p.log_softmax(-1)[..., 0]
    loss, metrics = core['compute_self_distillation_loss'](
        sampled, q.log_softmax(-1)[..., 0].detach(), torch.ones(2, 4), cfg,
        old_log_probs=sampled.detach(), student_topk_log_probs=lp[..., :-1],
        teacher_topk_log_probs=lq[..., :-1], masked_topk_log_probs=ln[..., :-1],
        loss_agg_mode='seq-mean-token-mean')
    loss.backward()
    assert p.grad is not None and p.grad.abs().sum() > 0
    assert q.grad is None and n.grad is None
    assert p.grad[:, 0].abs().sum() == 0
    assert 'ead/weight_ess_fraction' in metrics


def test_loss_and_logit_gradient_match_reference_including_importance_correction():
    """Independent closed-form reference, not a real BF16 worker parity test."""
    torch.manual_seed(19)
    logits = (torch.randn(3, 5, 109) * .3).requires_grad_()
    teacher = logits.detach() + torch.randn_like(logits) * .2
    masked = logits.detach() - (teacher - logits.detach()) * .6
    lp, lq, ln, _ = common_topk(logits, teacher, masked)
    response_mask = torch.tensor([[1., 1, 1, 1, 1], [1., 1, 1, 0, 0], [1., 1, 0, 0, 0]])
    sample_logp = logits.log_softmax(-1)[..., 7]
    log_ratio = torch.tensor([[1., .2, -.3, 2., -1.]]).expand(3, -1)
    old_logp = sample_logp.detach() - log_ratio
    cfg = OmegaConf.create(dict(ead_enabled=True, full_logit_distillation=True, distillation_topk=100,
                               distillation_add_tail=True, alpha=.5, is_clip=2.))
    actual, _ = load_core()['compute_self_distillation_loss'](
        sample_logp, teacher.log_softmax(-1)[..., 7], response_mask, cfg,
        old_log_probs=old_logp, student_topk_log_probs=lp[..., :-1],
        teacher_topk_log_probs=lq[..., :-1], masked_topk_log_probs=ln[..., :-1],
        loss_agg_mode='seq-mean-token-mean')
    p, q, n = lp.exp(), lq.exp(), ln.exp()
    mixture = (p + q) / 2
    js = ((p * (lp - mixture.log()) + q * (lq - mixture.log())) / 2).sum(-1)
    with torch.no_grad():
        scale = p.clamp_min(1e-12).sqrt()
        weights = F.cosine_similarity((q - p) / scale, (p - n) / scale, dim=-1).clamp(0, 1)
        correction = (sample_logp - old_logp).clamp(-20, 20).exp().clamp(max=2)
    eligible = response_mask.clone()
    eligible[:, 0] = 0
    expected = ((js * weights * correction * eligible).sum(-1) / eligible.sum(-1)).mean()
    actual_grad = torch.autograd.grad(actual, logits, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-5)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-8, rtol=2e-4)


def test_all_empty_loss_has_finite_zero_gradient():
    logits = torch.randn(2, 3, 107, requires_grad=True)
    lp, lq, ln, _ = common_topk(logits, logits.detach() + .1, logits.detach() - .1)
    cfg = OmegaConf.create(dict(ead_enabled=True, full_logit_distillation=True, distillation_topk=100,
                               distillation_add_tail=True, alpha=.5, is_clip=2.))
    sampled = logits.log_softmax(-1)[..., 0]
    loss, _ = load_core()['compute_self_distillation_loss'](
        sampled, sampled.detach(), torch.zeros(2, 3), cfg, old_log_probs=sampled.detach(),
        student_topk_log_probs=lp[..., :-1], teacher_topk_log_probs=lq[..., :-1],
        masked_topk_log_probs=ln[..., :-1], loss_agg_mode='seq-mean-token-mean')
    loss.backward()
    assert loss.item() == 0 and torch.isfinite(logits.grad).all() and logits.grad.count_nonzero() == 0


def test_empty_rows_preserve_loss_and_gradient_across_microbatch_partitions():
    torch.manual_seed(34)
    logits = torch.randn(3, 4, 107, requires_grad=True)
    teacher = logits.detach() + torch.randn_like(logits) * .2
    masked = 2 * logits.detach() - teacher
    lp, lq, ln, _ = common_topk(logits, teacher, masked)
    sampled = logits.log_softmax(-1)[..., 0]
    # Middle row is empty after the mandatory forced-prefix mask.
    mask = torch.tensor([[1., 1, 1, 1], [1., 0, 0, 0], [1., 1, 0, 0]])
    cfg = OmegaConf.create(dict(ead_enabled=True, full_logit_distillation=True, distillation_topk=100,
                               distillation_add_tail=True, alpha=.5, is_clip=2.))
    compute = load_core()['compute_self_distillation_loss']

    def part(indices):
        return compute(sampled[indices], sampled[indices].detach(), mask[indices], cfg,
                       old_log_probs=sampled[indices].detach(), student_topk_log_probs=lp[indices, ..., :-1],
                       teacher_topk_log_probs=lq[indices, ..., :-1], masked_topk_log_probs=ln[indices, ..., :-1],
                       loss_agg_mode='seq-mean-token-mean')[0]

    combined = part(slice(None))
    split = part(slice(0, 2)) * (2 / 3) + part(slice(2, 3)) * (1 / 3)
    singles = sum(part(slice(i, i + 1)) / 3 for i in range(3))
    torch.testing.assert_close(combined, split)
    torch.testing.assert_close(combined, singles)
    full_grad = torch.autograd.grad(combined, logits, retain_graph=True)[0]
    split_grad = torch.autograd.grad(split, logits, retain_graph=True)[0]
    single_grad = torch.autograd.grad(singles, logits)[0]
    torch.testing.assert_close(full_grad, split_grad)
    torch.testing.assert_close(full_grad, single_grad)


def test_new_loss_argument_does_not_shift_upstream_positional_api():
    parameters = list(inspect.signature(load_core()['compute_self_distillation_loss']).parameters)
    assert parameters[:15] == [
        'student_log_probs', 'teacher_log_probs', 'response_mask', 'self_distillation_config',
        'old_log_probs', 'student_all_log_probs', 'teacher_all_log_probs', 'student_topk_log_probs',
        'teacher_topk_log_probs', 'self_distillation_mask', 'loss_agg_mode', 'rollout_is_weights',
        'batch_num_tokens', 'global_batch_size', 'loss_scale_factor',
    ]
