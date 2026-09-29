import pytest

from ead.evaluation.answer_protocol import grade_answer, resolve_task
from ead.evaluation.judge import hybrid_rule, judge_with_client


@pytest.mark.parametrize('answer,expected', [('Final answer: B', True), ('Based on the image', False),
                                           ('Final answer: A or B', False), ('B. Blue', True)])
def test_typed_mcq(answer, expected):
    assert grade_answer(answer, 'B')['correct'] is expected


def test_numeric_count_is_task_typed():
    record = {'query': 'How many? Answer using Arabic numerals.'}
    kind, _ = resolve_task(record, 'zoombench')
    assert kind == 'count'
    assert grade_answer('Final answer: 3', '3', task_type=kind)['correct']
    assert not grade_answer('I see 1, then 2, then 3 things.', '3', task_type=kind)['correct']
    with pytest.raises(ValueError):
        grade_answer('A', 'D', ('A', 'B'))


def test_unknown_hybrid_goes_to_judge_and_invalid_reply_fails():
    row = {'query': 'A. blue B. red', 'response': 'A', 'model_answer': 'Cannot determine.'}
    assert hybrid_rule(row, 'vstar', math_grader=lambda a, b: False) is None
    from types import SimpleNamespace
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='maybe'))]))))
    with pytest.raises(ValueError, match='Judge'):
        judge_with_client(client, row, 'vstar', 'test-judge')
