"""Export only the Student using the upstream FSDP merger. Trust your source checkpoint."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from ead.checkpoint import require_checkpoint


def merge_command(checkpoint, output):
    return [sys.executable, '-m', 'verl.model_merger', 'merge', '--backend', 'fsdp',
            '--local_dir', str(Path(checkpoint) / 'actor'), '--target_dir', str(output)]


def export_student(checkpoint, output, world_size=8):
    checkpoint, output = Path(checkpoint).resolve(), Path(output).absolute()
    require_checkpoint(checkpoint, world_size)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.ead-export-', dir=output.parent))
    subprocess.run(merge_command(checkpoint, staging), check=True)
    for required in ('config.json', 'tokenizer_config.json'):
        if not (staging / required).is_file():
            raise ValueError(f'Incomplete HF export, missing {required}; retained at {staging}')
    # Transformers 5 can save image settings inside the unified processor config.
    if not (staging / 'preprocessor_config.json').is_file():
        unified = staging / 'processor_config.json'
        processor = json.loads(unified.read_text()) if unified.is_file() else {}
        image_processor = processor.get('image_processor')
        if not isinstance(image_processor, dict) or not image_processor:
            raise ValueError(f'Incomplete HF export, missing image processor config; retained at {staging}')
    if not list(staging.glob('*.safetensors')):
        raise ValueError(f'No exported Student tensors at {staging}')
    (staging / 'ead-export.json').write_text(json.dumps({'source': str(checkpoint), 'role': 'student'}, indent=2))
    staging.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(export_student(args.checkpoint, args.output))


if __name__ == '__main__':
    main()
