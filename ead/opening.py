"""Training-only, exactly one forced token; no supervision on that token."""


def prepare_prefix(prompt_ids, tokenizer, response_length):
    prefix = tokenizer.encode('The', add_special_tokens=False)
    if len(prefix) != 1 or tokenizer.decode(prefix) != 'The':
        raise ValueError('The must encode and decode as exactly one token')
    if response_length <= len(prefix):
        raise ValueError('response budget must leave room for a continuation')
    return list(prompt_ids) + prefix, prefix, response_length - len(prefix)


def mask_forced_prefix(loss_mask):
    result = loss_mask.clone()
    result[:, 0] = 0
    return result
