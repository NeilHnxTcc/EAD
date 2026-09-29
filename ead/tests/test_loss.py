import torch

from ead.loss import add_tail, cosine_weights, positive_cosine, common_topk


def test_cosine_geometry_and_detach():
    u = torch.tensor([[1., 0], [1., 0], [1., 0], [0., 0]], requires_grad=True)
    v = torch.tensor([[8., 0], [-1., 0], [0., 2], [1., 1]], requires_grad=True)
    w = positive_cosine(u, v)
    torch.testing.assert_close(w, torch.tensor([1., 0., 0., 0.]))
    assert not w.requires_grad
    torch.testing.assert_close(positive_cosine(u * 1e-20, v * 1e20), w)


def test_common_topk_uses_student_ids_and_full_normalization():
    p = torch.tensor([[[4., 3., 2., 1.]]], requires_grad=True)
    q = torch.tensor([[[1., 2., 3., 4.]]], requires_grad=True)
    n = torch.tensor([[[2., 1., 4., 3.]]], requires_grad=True)
    lp, lq, ln, ids = common_topk(p, q, n, k=2)
    assert ids.tolist() == [[[0, 1]]]
    torch.testing.assert_close(lq.exp()[..., :2], q.softmax(-1).detach()[..., :2])
    for value in (lp, lq, ln):
        torch.testing.assert_close(value.exp().sum(-1), torch.ones(1, 1))
    assert lp.requires_grad and not lq.requires_grad and not ln.requires_grad


def test_weights_match_reference_formula():
    torch.manual_seed(42)
    tensors = [torch.randn(2, 7, 109, requires_grad=True) for _ in range(3)]
    p, q, n, _ = common_topk(*tensors, k=100)
    mask = torch.tensor([[1] * 7, [1, 1, 1, 0, 0, 0, 0]])
    with torch.no_grad():
        scale = p.exp().clamp_min(1e-12).sqrt()
        u, v = (q.exp() - p.exp()) / scale, (p.exp() - n.exp()) / scale
        expected = torch.nn.functional.cosine_similarity(u, v, dim=-1).clamp(0, 1) * mask
    torch.testing.assert_close(cosine_weights(p, q, n, mask), expected, atol=1e-7, rtol=1e-5)


def test_tail_is_finite_at_unit_mass():
    lp = torch.tensor([[[0., -100.]]], requires_grad=True)
    output = add_tail(lp)
    assert torch.isfinite(output).all()
    output.exp().sum().backward()
    assert torch.isfinite(lp.grad).all()
