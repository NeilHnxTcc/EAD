"""Detached positive Fisher cosine. JS and distributed reduction remain upstream."""
import torch


def add_tail(log_probs):
    # Identical to Vision-OPD's compressed-vocabulary tail convention.
    log_s = torch.logsumexp(log_probs, dim=-1, keepdim=True).clamp(max=-1e-7)
    return torch.cat([log_probs, torch.log(-torch.expm1(log_s))], dim=-1)


def common_topk(student_logits, teacher_logits, masked_logits, k=100):
    """CPU/reference implementation of the actor's shared Student Top-K support."""
    lp = student_logits.float().log_softmax(-1)
    ids = lp.topk(k, dim=-1).indices.detach()
    lq = teacher_logits.detach().float().log_softmax(-1)
    ln = masked_logits.detach().float().log_softmax(-1)
    return (*(add_tail(x.gather(-1, ids)) for x in (lp, lq, ln)), ids)


@torch.no_grad()
def positive_cosine(u, v):
    # Two-stage normalization prevents overflow without suppressing tiny nonzero vectors.
    tiny = torch.finfo(torch.float32).tiny
    u, v = u.detach().float(), v.detach().float()
    u = u / u.abs().amax(dim=-1, keepdim=True).clamp_min(tiny)
    v = v / v.abs().amax(dim=-1, keepdim=True).clamp_min(tiny)
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(tiny)
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(tiny)
    return (u * v).sum(-1).clamp(0, 1)


@torch.no_grad()
def cosine_weights(student_log_probs, teacher_log_probs, masked_log_probs, eligible_mask):
    if not (student_log_probs.shape == teacher_log_probs.shape == masked_log_probs.shape):
        raise ValueError('All branches must share Student Top-K IDs plus tail')
    if student_log_probs.shape[:-1] != eligible_mask.shape:
        raise ValueError('gate/mask shape mismatch')
    p, q, n = [x.detach().float().exp() for x in (student_log_probs, teacher_log_probs, masked_log_probs)]
    scale = p.clamp_min(1e-12).sqrt()
    return positive_cosine((q - p) / scale, (p - n) / scale) * eligible_mask.float()
