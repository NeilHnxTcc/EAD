import pytest
import torch

from ead.opening import prepare_prefix, mask_forced_prefix


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [791]

    def decode(self, ids):
        return 'The'


def test_force_the_budget_and_masks():
    original = [2, 3, 4]
    request, prefix, remaining = prepare_prefix(original, Tokenizer(), 1024)
    assert request == [2, 3, 4, 791] and prefix == [791]
    assert original == [2, 3, 4]
    assert remaining == 1023
    attention = torch.ones(2, 5)
    loss_mask = mask_forced_prefix(attention)
    assert attention[:, 0].eq(1).all()
    assert loss_mask[:, 0].eq(0).all()
    assert loss_mask[:, 1:].eq(1).all()


def test_multitoken_the_rejected():
    tokenizer = Tokenizer()
    tokenizer.encode = lambda *args, **kwargs: [3, 4]
    with pytest.raises(ValueError):
        prepare_prefix([], tokenizer, 1024)
