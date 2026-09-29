"""OpenAI-compatible inference with complete-row audits and strict resumability."""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import importlib.metadata
from io import BytesIO
import json
import mimetypes
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from PIL import Image


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def model_hash(path):
    root = Path(path).resolve()
    candidates = sorted(p for p in root.iterdir() if p.is_file() and
                        (p.suffix in ('.json', '.safetensors', '.bin', '.jinja') or p.name.endswith('.model')))
    if not any(p.suffix in ('.safetensors', '.bin') for p in candidates):
        raise ValueError('Model must be a complete local HF export containing weights')
    return {p.name: file_hash(p) for p in candidates}


def require_same_manifest(saved, current):
    if saved != current:
        raise ValueError('Resume manifest mismatch: model/data/config/protocol must all match')


def bind_source_rows(rows, sources, *, scored=False):
    """Reject changed GT/schema and rebuild records from authoritative source rows."""
    source_by_id = {row['sample_uid']: row for row in sources}
    generated = {'model_answer', 'finish_reason', 'completion_tokens'}
    if scored:
        generated = {'judge', 'judge_source', 'judge_raw', 'judge_model', 'pred_option',
                     'prediction', 'gold', 'correct', 'extraction_status', 'extraction_source',
                     'parser_version', 'parser_sha256', 'task_type', 'valid_options',
                     'protocol_version', 'protocol_sha256'}
    bound = []
    for row in rows:
        source = source_by_id.get(row.get('sample_uid'))
        if source is None or any(key not in row or row[key] != value for key, value in source.items()):
            raise ValueError('Cached source fields differ from canonical input')
        extra = set(row) - set(source)
        if not extra.issubset(generated):
            raise ValueError('Unexpected cached source fields: ' + ', '.join(sorted(extra - generated)))
        bound.append(dict(source, **{key: row[key] for key in extra}))
    return bound


def image_uri(path, benchmark):
    path = Path(path)
    if benchmark == 'vstar':
        with Image.open(path) as source:
            img = source.convert('RGB')
        while True:
            buffer = BytesIO()
            img.save(buffer, format='PNG')
            data = buffer.getvalue()
            if len(data) <= 20 * 1024 * 1024 or min(img.size) <= 100:
                break
            img = img.resize(tuple(int(x * .75) for x in img.size), Image.Resampling.LANCZOS)
        mime = 'image/png'
    else:
        data, mime = path.read_bytes(), mimetypes.guess_type(path)[0] or 'image/jpeg'
    return f'data:{mime};base64,' + base64.b64encode(data).decode()


def build_request(model, row, data_uri, config):
    params = dict(config['request'])
    template = params.pop('chat_template_kwargs')
    return dict(model=model, messages=[{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': data_uri}},
        {'type': 'text', 'text': row['query'].replace('<image>', '').strip()},
    ]}], **params, extra_body={'chat_template_kwargs': template})


def audit_rows(rows, expected_uids, *, judged=False):
    actual = [row.get('sample_uid') for row in rows]
    problems, warnings = [], []
    if len(actual) != len(set(actual)) or None in actual:
        problems.append('missing/duplicate UID')
    if set(actual) != set(expected_uids):
        problems.append('missing/unexpected rows')
    for row in rows:
        text = row.get('model_answer')
        if not isinstance(text, str) or not text.strip():
            problems.append(f"empty answer: {row.get('sample_uid')}")
            continue
        if row.get('model_failure') or any(marker in text for marker in ('[API_ERROR]', '[FUTURE_ERROR]', '[MODEL_FAILURE]')):
            problems.append(f"failed answer: {row.get('sample_uid')}")
        # Never drop or mark a case wrong merely because it is long/repetitive.
        longest = count = 0
        previous = None
        for line in (x.strip() for x in text.splitlines() if x.strip()):
            count = count + 1 if line == previous else 1
            longest, previous = max(longest, count), line
        if longest >= 20 or len(text) > 10000:
            warnings.append(row['sample_uid'])
        if judged and row.get('judge') not in ('Yes', 'No'):
            problems.append(f"invalid Judge: {row.get('sample_uid')}")
    return {'passed': not problems, 'rows': len(rows), 'expected': len(expected_uids),
            'problems': problems, 'warnings': warnings, 'policy': 'vllm028-warning-gate-v1'}


def read_jsonl(path):
    if not Path(path).exists():
        return []
    # Truncated/malformed lines are not silently discarded on resume.
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def process_rows(rows, output, worker, workers):
    """Append only successful rows. Retry failed rows on an explicit later --resume."""
    output = Path(output)
    existing = read_jsonl(output)
    ids = [row['sample_uid'] for row in existing]
    wanted = {row['sample_uid'] for row in rows}
    if len(set(ids)) != len(ids) or not set(ids).issubset(wanted):
        raise ValueError('Existing output contains duplicate/unexpected rows')
    done = set(ids)
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as executor, output.open('a') as stream:
        futures = {executor.submit(worker, row): row for row in rows if row['sample_uid'] not in done}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:
                failures.append({'sample_uid': futures[future]['sample_uid'], 'error_type': type(exc).__name__})
                continue
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
    if failures:
        output.with_suffix('.errors.json').write_text(json.dumps(failures, indent=2))
        raise RuntimeError(f'{len(failures)} rows failed; no complete score. Use --resume to retry.')
    return read_jsonl(output)


def infer_one(client, model, row, benchmark, config):
    response = client.chat.completions.create(**build_request(model, row, image_uri(row['images'][0], benchmark), config))
    choice = response.choices[0]
    text = choice.message.content or ''
    result = dict(row, model_answer=text, finish_reason=choice.finish_reason,
                  completion_tokens=getattr(getattr(response, 'usage', None), 'completion_tokens', None))
    if not audit_rows([result], [row['sample_uid']])['passed']:
        raise ValueError('Empty or failed generation')
    return result


def server_command(model, config, port):
    cfg = config['server']
    command = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--model', str(model),
               '--served-model-name', 'ead', '--host', '127.0.0.1', '--port', str(port), '--trust-remote-code']
    for key in ('dtype', 'tensor_parallel_size', 'gpu_memory_utilization', 'max_model_len',
                'max_num_batched_tokens', 'max_num_seqs', 'seed'):
        command.extend(['--' + key.replace('_', '-'), str(cfg[key])])
    command.extend(['--enable-chunked-prefill', '--no-enable-prefix-caching',
                    '--additional-config', json.dumps(cfg['additional_config'])])
    if cfg['enforce_eager']:
        command.append('--enforce-eager')
    return command


@contextmanager
def local_server(model, config, output):
    version = importlib.metadata.version('vllm')
    if version.split('+')[0] != config['runtime']['vllm']:
        raise RuntimeError(f"Evaluation requires vLLM {config['runtime']['vllm']}, got {version}")
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    command = server_command(model, config, port)
    (Path(output) / 'server-command.json').write_text(json.dumps(command, indent=2))
    with (Path(output) / 'server.log').open('a') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 1200
            while True:
                if process.poll() is not None:
                    raise RuntimeError('vLLM exited during startup; inspect server.log')
                try:
                    with urlopen(f'http://127.0.0.1:{port}/health', timeout=3) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError('vLLM startup exceeded 20 minutes')
                time.sleep(2)
            yield f'http://127.0.0.1:{port}/v1'
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
