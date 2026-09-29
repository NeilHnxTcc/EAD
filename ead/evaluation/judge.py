"""Frozen rule ordering + explicit configurable LLM fallback; errors are never No."""
import hashlib
import importlib.metadata
from pathlib import Path

from . import hybrid_rules as rules
from .answer_protocol import grade_answer, resolve_task, protocol_sha256


def hybrid_rule(row, benchmark, math_grader=None):
    answer = rules.extract_answer(row['model_answer'])
    gold, question = row['response'], row['query'].replace('<image>', '')
    if benchmark == 'pope':
        pred = rules.pope_extract(answer)
        if pred in ('yes', 'no'):
            return {'judge': 'Yes' if pred == gold.strip().lower() else 'No', 'judge_source': 'pope_exact'}
    if benchmark == 'mmvp':
        pred = rules.normalize_mmvp_option(answer)
        if pred:
            return {'judge': 'Yes' if pred == rules.normalize_mmvp_option(gold) else 'No',
                    'judge_source': 'mmvp_option', 'pred_option': pred}
    if math_grader is None:
        from mathruler.grader import grade_answer as math_grader
    try:
        correct = math_grader(gold, answer)
    except Exception:
        correct = False
    if correct:
        return {'judge': 'Yes', 'judge_source': 'mathruler'}
    if benchmark not in ('pope', 'mmvp'):
        pred, source = rules.extract_mcq_prediction(question, answer)
        if pred:
            return {'judge': 'Yes' if pred == rules.extract_mcq_option(gold) else 'No',
                    'judge_source': 'mcq_' + source, 'pred_option': pred}
    return None


def judge_with_client(client, row, benchmark, model):
    prompt = rules.build_judge_prompt(row['query'].replace('<image>', ''), row['response'],
                                     rules.extract_answer(row['model_answer']),
                                     is_mcq=benchmark not in ('pope', 'mmvp'))
    response = client.chat.completions.create(
        model=model, messages=[{'role': 'user', 'content': prompt}], temperature=0, max_tokens=16,
        extra_body={'chat_template_kwargs': {'enable_thinking': False},
                    'structured_outputs': {'choice': ['Yes', 'No']}},
    )
    raw = response.choices[0].message.content or ''
    normalized = rules.normalize_judge_response(raw)
    if normalized not in ('Yes', 'No'):
        raise ValueError('Judge returned neither Yes nor No')
    return {'judge': normalized, 'judge_raw': raw, 'judge_source': 'llm', 'judge_model': model}


def score_row(row, benchmark, protocol, client=None, judge_model=None):
    if protocol == 'typed-v2.2-diagnostic':
        kind, options = resolve_task(row, 'mme-realworld' if benchmark == 'mme-realworld-en' else benchmark)
        result = grade_answer(row['model_answer'], row['response'], options, task_type=kind)
        return dict(row, **result, judge='Yes' if result['correct'] else 'No', judge_source='typed-v2.2-diagnostic')
    decision = hybrid_rule(row, benchmark)
    if decision is None:
        if client is None or not judge_model:
            raise ValueError('Unresolved hybrid case requires configured Judge endpoint/model/key')
        decision = judge_with_client(client, row, benchmark, judge_model)
    return dict(row, **decision)


def protocol_identity(protocol, model=None, endpoint=None):
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(rules.__file__)):
        digest.update(path.read_bytes())
    result = {'name': protocol, 'code_sha256': digest.hexdigest(), 'typed_sha256': protocol_sha256()}
    if protocol == 'hybrid-v1':
        # Missing mathruler is a protocol error, not a silently different evaluation.
        result.update(mathruler=importlib.metadata.version('mathruler'), judge_model=model,
                      judge_endpoint=endpoint, judge_max_tokens=16)
    return result
