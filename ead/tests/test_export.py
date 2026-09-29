import json
from pathlib import Path

import pytest

from ead.scripts import export
from ead.scripts.export import merge_command


def test_export_targets_student_only(tmp_path):
    command = merge_command(tmp_path / 'global_step_65', tmp_path / 'hf')
    assert command[command.index('--local_dir') + 1] == str(tmp_path / 'global_step_65/actor')
    assert not any('ema_teacher' in item for item in command)


@pytest.mark.parametrize('layout', ['legacy', 'unified', 'missing', 'text-only'])
def test_export_accepts_image_processor_layouts(tmp_path, monkeypatch, layout):
    monkeypatch.setattr(export, 'require_checkpoint', lambda *args: None)

    def fake_merge(command, check):
        staging = Path(command[command.index('--target_dir') + 1])
        for name in ('config.json', 'tokenizer_config.json', 'model.safetensors'):
            (staging / name).write_text('{}')
        if layout == 'legacy':
            (staging / 'preprocessor_config.json').write_text('{}')
        elif layout in ('unified', 'text-only'):
            config = {'processor_class': 'Qwen3VLProcessor'}
            if layout == 'unified':
                config['image_processor'] = {'image_processor_type': 'Qwen2VLImageProcessor'}
            (staging / 'processor_config.json').write_text(json.dumps(config))

    monkeypatch.setattr(export.subprocess, 'run', fake_merge)
    output = tmp_path / 'hf'
    if layout in ('legacy', 'unified'):
        assert export.export_student(tmp_path / 'checkpoint', output) == output
        assert json.loads((output / 'ead-export.json').read_text())['role'] == 'student'
    else:
        with pytest.raises(ValueError, match='image processor'):
            export.export_student(tmp_path / 'checkpoint', output)
        assert not output.exists()
