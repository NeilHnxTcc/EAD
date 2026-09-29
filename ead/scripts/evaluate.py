"""Free-generation evaluation on ten benchmarks. No Force-The at inference."""
import argparse
from functools import partial
import importlib.metadata
import json
import os
from pathlib import Path

from ead.config import evaluation_config
from ead.evaluation.benchmarks import FILES, engineering_subset, load_benchmark
from ead.evaluation.inference import (
    audit_rows, bind_source_rows, file_hash, infer_one, local_server, model_hash, process_rows, read_jsonl,
    require_same_manifest,
)
from ead.evaluation.judge import protocol_identity, score_row
from ead.evaluation.summary import aggregate, benchmark_score


def bind_manifest(path, identity, resume):
    if path.exists():
        if not resume:
            raise FileExistsError(f'Use --resume for existing output: {path.parent}')
        require_same_manifest(json.loads(path.read_text()), identity)
    else:
        path.write_text(json.dumps(identity, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Complete local Student HF export')
    parser.add_argument('--data-root', required=True, help='Upstream eval prepared JSON/image directory')
    parser.add_argument('--benchmarks', default='all', help='all or comma-separated names')
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stage', choices=['infer', 'score', 'all'], default='all')
    parser.add_argument('--protocol', choices=['hybrid-v1', 'typed-v2.2-diagnostic'], default='hybrid-v1')
    parser.add_argument('--limit', type=int, default=0, help='Explicit engineering subset, never a full-benchmark score')
    parser.add_argument('--dry-run', action='store_true', help='Print config only; no files, model, API or GPU access')
    args = parser.parse_args()
    names = list(FILES) if args.benchmarks == 'all' else args.benchmarks.split(',')
    if not names or len(set(names)) != len(names) or any(name not in FILES for name in names):
        parser.error('Invalid or duplicate benchmark names')
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    config = evaluation_config()
    if args.dry_run:
        print(json.dumps({'benchmarks': names, 'config': config, 'protocol': args.protocol,
                          'stage': args.stage, 'limit': args.limit}, indent=2))
        return
    output = Path(args.output)
    if output.exists() and not args.resume:
        raise FileExistsError('Output already exists; use --resume or a new output directory')
    if args.stage == 'score' and not output.exists():
        raise ValueError('Offline score requires existing inference output')
    data = {name: load_benchmark(args.data_root, name) for name in names}
    if args.limit:
        data = {name: engineering_subset(rows, name, args.limit) for name, rows in data.items()}
    images = {row['images'][0] for rows in data.values() for row in rows}
    identity = {
        'model': model_hash(args.model), 'config': config, 'limit': args.limit, 'benchmarks': names,
        'data': {name: file_hash(Path(args.data_root) / FILES[name]) for name in names},
        'images': {path: file_hash(path) for path in sorted(images)},
        'inference_sha256': file_hash(Path(__file__).parents[1] / 'evaluation/inference.py'),
        'benchmark_loader_sha256': file_hash(Path(__file__).parents[1] / 'evaluation/benchmarks.py'),
    }
    if args.stage != 'score':
        import torch
        identity['runtime'] = {key: importlib.metadata.version(key) for key in ('vllm', 'torch', 'transformers')}
        identity['runtime']['cuda'] = torch.version.cuda
    else:
        # No vLLM import or server startup when scoring saved answers.
        identity['runtime'] = json.loads((output / 'inference-manifest.json').read_text())['runtime']
    output.mkdir(parents=True, exist_ok=args.resume)
    bind_manifest(output / 'inference-manifest.json', identity, args.resume)
    if args.stage in ('infer', 'all'):
        from openai import OpenAI
        with local_server(args.model, config, output) as endpoint, OpenAI(base_url=endpoint, api_key='EMPTY', timeout=3600) as client:
            for name, rows in data.items():
                process_rows(rows, output / f'{name}.answers.jsonl',
                             partial(infer_one, client, 'ead', benchmark=name, config=config), config['parallel_workers'])
    answers = {name: read_jsonl(output / f'{name}.answers.jsonl') for name in names}
    for name, rows in answers.items():
        report = audit_rows(rows, [row['sample_uid'] for row in data[name]])
        (output / f'{name}.integrity.json').write_text(json.dumps(report, indent=2))
        if not report['passed']:
            raise ValueError(f'Incomplete inference for {name}; no score: {report["problems"]}')
        answers[name] = bind_source_rows(rows, data[name])
    if args.stage == 'infer':
        return
    judge_model, endpoint = os.environ.get('JUDGE_MODEL'), os.environ.get('JUDGE_BASE_URL')
    protocol = protocol_identity(args.protocol, judge_model, endpoint)
    score_identity = {'inference': identity, 'protocol': protocol,
                      'answers': {name: file_hash(output / f'{name}.answers.jsonl') for name in names}}
    bind_manifest(output / 'score-manifest.json', score_identity, args.resume)
    judge_client = None
    if args.protocol == 'hybrid-v1':
        if not all((judge_model, endpoint, os.environ.get('JUDGE_API_KEY'))):
            raise ValueError('Formal hybrid scoring requires JUDGE_BASE_URL, JUDGE_MODEL, JUDGE_API_KEY')
        from openai import OpenAI
        judge_client = OpenAI(base_url=endpoint, api_key=os.environ['JUDGE_API_KEY'], timeout=600)
    scores = {}
    try:
        for name, rows in answers.items():
            judged = process_rows(rows, output / f'{name}.scores.jsonl',
                                  partial(score_row, benchmark=name, protocol=args.protocol,
                                          client=judge_client, judge_model=judge_model), 32)
            audit = audit_rows(judged, [row['sample_uid'] for row in data[name]], judged=True)
            if not audit['passed']:
                raise ValueError(f'Invalid judging: {name}')
            judged = bind_source_rows(judged, rows, scored=True)
            scores[name] = benchmark_score(name, judged)
    finally:
        if judge_client is not None:
            judge_client.close()
    result = {'scope': 'engineering-subset' if args.limit else 'full-input-datasets',
              'protocol': protocol, 'results': scores if args.limit else aggregate(scores)}
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
