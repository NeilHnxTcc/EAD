"""Train the only supported EAD recipe; --dry-run is CPU-only and side-effect free."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

from omegaconf import OmegaConf

from ead.config import training_config


def require_resume_contract(saved, cfg, data_sha256):
    if saved['data_sha256'] != data_sha256:
        raise ValueError('Resume data hash differs from the original run')
    old = json.loads(json.dumps(saved['config']))
    new = OmegaConf.to_container(cfg, resolve=True)
    for value in (old, new):
        for key in ('resume_mode', 'resume_from_path', 'ead_verify_stop_step'):
            value['trainer'].pop(key, None)
    if old != new:
        raise ValueError('Resume config differs from the original run')


def validate_inputs(cfg):
    import pandas as pd

    source = Path(cfg.data.train_files[0])
    frame = pd.read_parquet(source)
    for key in ('images', 'bbox_images', 'negative_bbox_images', 'prompt'):
        if key not in frame:
            raise ValueError(f'Missing training field: {key}')
    for row in frame.to_dict('records'):
        for key in ('images', 'bbox_images', 'negative_bbox_images'):
            entries = list(row[key])
            if len(entries) != 1 or not Path(entries[0]['path']).is_file():
                raise ValueError(f'Missing or ambiguous image in {key}')
    if not Path(cfg.actor_rollout_ref.model.path).is_dir():
        raise ValueError('model-path must be an existing local HF model directory')
    return {'data_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'data_rows': len(frame)}


def launch(cfg, *, dry_run=False):
    if dry_run:
        print(OmegaConf.to_json(cfg) if hasattr(OmegaConf, 'to_json') else
              json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))
        return
    output = Path(cfg.trainer.default_local_dir)
    resume = cfg.trainer.resume_from_path
    if output.exists() and not resume:
        raise FileExistsError(f'Output already exists; choose a new directory or explicit --resume: {output}')
    if resume:
        from ead.checkpoint import require_checkpoint
        require_checkpoint(Path(resume), cfg.trainer.n_gpus_per_node)
    provenance = validate_inputs(cfg)
    if resume:
        original_manifest = Path(resume).parent / 'train-manifest.json'
        if not original_manifest.is_file():
            raise ValueError('EAD resume requires the original train-manifest.json')
        require_resume_contract(json.loads(original_manifest.read_text()), cfg, provenance['data_sha256'])
    expected = {'torch': '2.10.0', 'vllm': '0.18.0', 'transformers': '5.5.0'}
    versions = {key: importlib.metadata.version(key) for key in expected}
    for key, version in versions.items():
        if version.split('+')[0] != expected[key]:
            raise RuntimeError(f'{key}={version}; training contract requires {expected[key]}')
    output.mkdir(parents=True, exist_ok=bool(resume))
    manifest = {'versions': versions, **provenance,
                'config': OmegaConf.to_container(cfg, resolve=True)}
    target = output / ('resume-manifest.json' if resume else 'train-manifest.json')
    target.write_text(json.dumps(manifest, indent=2) + '\n')
    OmegaConf.save(cfg, output / 'resolved.yaml')
    os.environ.setdefault('VLLM_USE_V1', '1')
    os.environ.setdefault('RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES', '1')
    from verl.trainer.main_ppo import run_ppo
    run_ppo(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-size', choices=['4b', '9b'], required=True)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', help='Trusted complete global_step_N checkpoint')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    cfg = training_config(args.model_size, args.model_path, args.data, args.output, args.resume)
    launch(cfg, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
