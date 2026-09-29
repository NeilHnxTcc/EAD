import json
import subprocess
import sys


def test_dry_run_does_not_launch_or_create_outputs(tmp_path):
    output = tmp_path / 'not-created'
    result = subprocess.run([sys.executable, '-m', 'ead.scripts.train', '--model-size', '4b',
                             '--model-path', '/models/4b', '--data', '/data/train.parquet',
                             '--output', str(output), '--dry-run'], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    config = json.loads(result.stdout)
    assert config['trainer']['total_training_steps'] == 65
    assert not output.exists()


def test_existing_output_rejected_before_loading_models(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'ead.scripts.train', '--model-size', '9b',
                             '--model-path', '/models/9b', '--data', '/data/train.parquet',
                             '--output', str(tmp_path)], text=True, capture_output=True)
    assert result.returncode != 0 and 'already exists' in result.stderr
