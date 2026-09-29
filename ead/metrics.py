"""Explicitly microbatch-level weight diagnostics (not global ESS estimates)."""
import math

import torch


@torch.no_grad()
def weight_statistics(weights, eligible_mask):
    values = weights.detach().float()[eligible_mask.bool()]
    zero = weights.new_zeros((), dtype=torch.float32)
    if not values.numel():
        return {key: zero for key in ('weight_mean', 'weight_std', 'weight_max', 'weight_ess_fraction',
                                     'weight_top1_mass', 'positive_fraction')}
    mass, square = values.sum(), values.square().sum()
    return {
        'weight_mean': values.mean(), 'weight_std': values.std(unbiased=False),
        'weight_max': values.max(), 'positive_fraction': (values > 0).float().mean(),
        'weight_ess_fraction': mass.square() / square.clamp_min(1e-30) / values.numel(),
        'weight_top1_mass': values.topk(max(1, math.ceil(.01 * values.numel()))).values.sum() / mass.clamp_min(1e-30),
    }


def rollout_statistics(batch, tokenizer):
    """Diagnostic only; ground truth never controls EAD weights or token eligibility."""
    from ead.evaluation.answer_protocol import grade_answer, resolve_task

    outputs = tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)
    prompts = tokenizer.batch_decode(batch.batch['prompts'], skip_special_tokens=True)
    rewards = batch.non_tensor_batch.get('reward_model')
    correct, resolved, available = 0, 0, 0
    for i, (question, answer) in enumerate(zip(prompts, outputs, strict=True)):
        gt = rewards[i].get('ground_truth') if rewards is not None and isinstance(rewards[i], dict) else None
        if gt is None:
            continue
        # Vision-OPD training schema is MCQ; never infer task type from gold/prediction.
        kind, options = resolve_task({'query': question, 'answer_type': 'mcq'})
        result = grade_answer(answer, gt, options, task_type=kind)
        available += 1
        correct += result['correct']
        resolved += result['prediction'] is not None
    length = batch.batch['response_mask'].sum(-1).float()
    return {'ead/rollout_accuracy': correct / available if available else float('nan'),
            'ead/rollout_labelled_count': available,
            'ead/rollout_resolved_fraction': resolved / available if available else float('nan'),
            'ead/rollout_length_tokens': length.mean().item(),
            'ead/rollout_length_chars': sum(map(len, outputs)) / max(len(outputs), 1)}
