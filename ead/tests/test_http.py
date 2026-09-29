from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

from openai import OpenAI
from PIL import Image
import pytest

from ead.config import evaluation_config
from ead.evaluation.inference import infer_one, process_rows, read_jsonl
from ead.evaluation.judge import judge_with_client


@contextmanager
def mock_api():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(request)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'id': 'mock', 'object': 'chat.completion', 'created': 1,
                'model': request['model'], 'choices': [{'index': 0, 'finish_reason': 'stop',
                'message': {'role': 'assistant', 'content': 'Yes' if request['model'] == 'judge' else 'B'}}],
                'usage': {'completion_tokens': 1, 'prompt_tokens': 4, 'total_tokens': 5}}).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with OpenAI(base_url=f'http://127.0.0.1:{server.server_port}/v1', api_key='test', max_retries=0) as client:
            yield client, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_real_http_request_and_judge_contract(tmp_path):
    image = tmp_path / 'image.png'
    Image.new('RGB', (3, 3)).save(image)
    row = {'sample_uid': 'a', 'images': [str(image)], 'query': 'A. red B. blue', 'response': 'B'}
    with mock_api() as (client, requests):
        result = infer_one(client, 'ead', row, 'vstar', evaluation_config())
        assert result['model_answer'] == 'B' and result['completion_tokens'] == 1
        assert requests[0]['seed'] == 42 and requests[0]['chat_template_kwargs'] == {'enable_thinking': False}
        assert judge_with_client(client, result, 'vstar', 'judge')['judge'] == 'Yes'
        assert requests[1]['structured_outputs'] == {'choice': ['Yes', 'No']}


def test_partial_failure_is_resumable_not_scored_wrong(tmp_path):
    rows = [{'sample_uid': 'a'}, {'sample_uid': 'b'}]
    def worker(row):
        if row['sample_uid'] == 'b':
            raise RuntimeError('network unavailable')
        return dict(row, model_answer='B')
    output = tmp_path / 'answers.jsonl'
    with pytest.raises(RuntimeError, match='rows failed'):
        process_rows(rows, output, worker, 1)
    assert len(read_jsonl(output)) == 1
    final = process_rows(rows, output, lambda row: dict(row, model_answer='A'), 1)
    assert len(final) == 2 and final[0]['model_answer'] == 'B'
