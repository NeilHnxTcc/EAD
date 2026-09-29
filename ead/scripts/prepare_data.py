"""Add local-mean negative_bbox_images to an explicit three-view source parquet."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ead.views import build_local_mean_negative, validate_view_record, verify_processor_grid


def prepare(source, data_root, output, processor=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Output must be a new directory: {output}')
    frame = pd.read_parquet(source)
    required = {'sample_id', 'original_image', 'bbox', 'images', 'bbox_images', 'prompt'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing source fields: {sorted(required - set(frame.columns))}')
    records = [validate_view_record(row, Path(data_root)) for row in frame.to_dict('records')]
    ids = [str(row['sample_id']) for row in records]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate sample_id')
    output.mkdir(parents=True)
    (output / 'negative').mkdir()
    metadata = []
    for index, record in enumerate(records):
        with Image.open(record['original_image']) as original, Image.open(record['images'][0]['path']) as student:
            negative, meta = build_local_mean_negative(original, student, record['bbox'])
            target = output / 'negative' / f'{index:06d}.png'
            negative.save(target)
            with Image.open(target) as roundtrip:
                if not np.array_equal(np.asarray(roundtrip), np.asarray(negative)):
                    raise ValueError('PNG roundtrip mismatch')
            if processor is not None:
                meta['image_grid_thw'] = verify_processor_grid(processor, student, negative)
            meta.update(sample_id=str(record['sample_id']), negative_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
            metadata.append(meta)
            record['negative_bbox_images'] = [{'path': str(target)}]
    pd.DataFrame(records).to_parquet(output / 'train.parquet', index=False)
    manifest = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'rows': len(records), 'processor_grid_checked': processor is not None, 'records': metadata}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--source-parquet', required=True)
    parser.add_argument('--output', required=True, help='New output directory')
    parser.add_argument('--model-path', help='Optional local model processor for patch-grid validation')
    args = parser.parse_args()
    processor = None
    if args.model_path:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(args.model_path)
    result = prepare(args.source_parquet, args.data_root, args.output, processor)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))


if __name__ == '__main__':
    main()
