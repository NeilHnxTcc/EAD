import pytest

from ead.evaluation.inference import audit_rows, build_request, require_same_manifest
from ead.config import evaluation_config


def test_request_contains_seed():
    request = build_request('model', {'query': 'look <image>'}, 'data:image/png;base64,eA==', evaluation_config())
    assert request['seed'] == 42
    assert request['temperature'] == 0 and request['max_tokens'] == 8192
    assert request['extra_body']['chat_template_kwargs']['enable_thinking'] is False
    assert request['messages'][0]['content'][1]['text'] == 'look'
    assert len(request['messages']) == 1


def test_protocol_change_rejects_resume():
    with pytest.raises(ValueError):
        require_same_manifest({'protocol': 'a'}, {'protocol': 'b'})


def test_integrity_never_drops_long_answers():
    records = [{'sample_uid': 'a', 'model_answer': ('same\n' * 22) + ('x' * 50001)}]
    report = audit_rows(records, ['a'])
    assert report['passed'] and report['warnings']
    assert not audit_rows(records * 2, ['a'])['passed']
    assert not audit_rows([{'sample_uid': 'a', 'model_answer': '[MODEL_FAILURE]'}], ['a'])['passed']


def test_eval_server_contract():
    config = evaluation_config()
    assert config['runtime']['vllm'] == '0.28.0'
    assert config['server']['max_model_len'] == 131072
    assert config['server']['enforce_eager'] is False
    assert config['server']['tensor_parallel_size'] == 8


@pytest.mark.parametrize('field,value', [
    ('response', 'B'), ('query', 'changed question'), ('type', '3D'), ('task_type', 'count'),
])
def test_cached_answers_cannot_change_benchmark_source_fields(field, value):
    from ead.evaluation.inference import bind_source_rows
    source = {'sample_uid': 'a', 'query': 'A. red B. blue', 'response': 'A', 'type': '2D', 'images': ['x.png']}
    saved = dict(source, model_answer='B', finish_reason='stop', completion_tokens=1)
    assert bind_source_rows([saved], [source])[0] == saved
    saved[field] = value
    with pytest.raises(ValueError, match='source fields'):
        bind_source_rows([saved], [source])


def test_cached_scores_cannot_change_answer_or_benchmark_fields():
    from ead.evaluation.inference import bind_source_rows
    answer = {'sample_uid': 'a', 'query': 'A. red B. blue', 'response': 'A', 'model_answer': 'A'}
    score = dict(answer, judge='Yes', judge_source='mathruler')
    assert bind_source_rows([score], [answer], scored=True)[0] == score
    with pytest.raises(ValueError, match='source fields'):
        bind_source_rows([dict(score, model_answer='B')], [answer], scored=True)


def test_eval_main_binds_cached_inputs_before_scoring():
    import ast
    from pathlib import Path
    from ead.scripts import evaluate
    source = ast.parse(Path(evaluate.__file__).read_text())
    bindings = [node for node in ast.walk(source) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == 'bind_source_rows']
    assert len(bindings) >= 2  # Both answers against canonical data and scores against answers.


@pytest.mark.parametrize('alter_gt', [False, True])
def test_offline_score_cli_checks_canonical_gt(tmp_path, monkeypatch, alter_gt):
    """Exercise the actual offline CLI with local files, without any inference/Judge server."""
    import json
    import sys
    from pathlib import Path
    from PIL import Image
    from ead.evaluation.benchmarks import FILES, load_benchmark
    from ead.evaluation.inference import file_hash, model_hash
    from ead.scripts import evaluate

    model, data, output = (tmp_path / name for name in ('model', 'data', 'output'))
    for directory in (model, data, output):
        directory.mkdir()
    (model / 'model.safetensors').write_bytes(b'fixture, never loaded')
    Image.new('RGB', (2, 2)).save(data / 'image.png')
    source = {'id': 1, 'query': 'Which color?\nA. Red\nB. Blue', 'response': 'A', 'images': ['image.png']}
    (data / FILES['vstar']).write_text(json.dumps([source]))
    canonical = load_benchmark(data, 'vstar')[0]
    identity = {
        'model': model_hash(model), 'config': evaluation_config(), 'limit': 0, 'benchmarks': ['vstar'],
        'data': {'vstar': file_hash(data / FILES['vstar'])},
        'images': {canonical['images'][0]: file_hash(data / 'image.png')},
        'inference_sha256': file_hash(Path(evaluate.__file__).parents[1] / 'evaluation/inference.py'),
        'benchmark_loader_sha256': file_hash(Path(evaluate.__file__).parents[1] / 'evaluation/benchmarks.py'),
        'runtime': {'vllm': 'offline-test'},
    }
    (output / 'inference-manifest.json').write_text(json.dumps(identity))
    answer = dict(canonical, model_answer='B', response='B' if alter_gt else 'A')
    (output / 'vstar.answers.jsonl').write_text(json.dumps(answer) + '\n')
    monkeypatch.setattr(sys, 'argv', ['evaluate', '--model', str(model), '--data-root', str(data),
                                    '--benchmarks', 'vstar', '--output', str(output), '--resume',
                                    '--stage', 'score', '--protocol', 'typed-v2.2-diagnostic'])
    if alter_gt:
        with pytest.raises(ValueError, match='source fields'):
            evaluate.main()
        assert not (output / 'summary.json').exists()
    else:
        evaluate.main()
        assert json.loads((output / 'summary.json').read_text())['results']['vstar'] == 0.
