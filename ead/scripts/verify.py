"""Explicit GPU engineering check: step1 save -> resume step2 -> Student export.

Run separately in each model's isolated output directory. It is never called by train.
The evaluation environment is separate; --eval-python additionally tests ten small subsets.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from ead.checkpoint import require_checkpoint
from ead.config import training_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-size', choices=['4b', '9b'], required=True)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--phase', choices=['all', 'smoke', 'resume', 'export'], default='all')
    parser.add_argument('--eval-python', help='Python in separate vLLM 0.28 environment; opt-in evaluation')
    parser.add_argument('--eval-data-root')
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if args.phase == 'all':
        for phase in ('smoke', 'resume', 'export'):
            subprocess.run([sys.executable, '-m', 'ead.scripts.verify', '--model-size', args.model_size,
                            '--model-path', args.model_path, '--data', args.data, '--output', str(output),
                            '--phase', phase], check=True)
        if args.eval_python:
            if not args.eval_data_root:
                parser.error('--eval-data-root required with --eval-python')
            subprocess.run([args.eval_python, '-m', 'ead.scripts.evaluate', '--model', str(output / 'student-hf'),
                            '--data-root', args.eval_data_root, '--output', str(output / 'eval-smoke'),
                            '--benchmarks', 'all', '--limit', '2'], check=True)
        return
    if args.phase == 'export':
        from ead.scripts.export import export_student
        export_student(output / 'global_step_2', output / 'student-hf')
        return
    resume = output / 'global_step_1' if args.phase == 'resume' else None
    cfg = training_config(args.model_size, args.model_path, args.data, output, resume)
    # Keep the formal scheduler horizon/warmup; change only engineering workload size.
    cfg.data.train_batch_size = cfg.actor_rollout_ref.actor.ppo_mini_batch_size = 8
    cfg.data.dataloader_num_workers = 0
    cfg.actor_rollout_ref.rollout.agent.num_workers = 2
    cfg.actor_rollout_ref.rollout.max_num_seqs = 16
    cfg.trainer.save_freq = 1
    cfg.trainer.ead_verify_stop_step = 1 if args.phase == 'smoke' else 2
    from ead.scripts.train import launch
    launch(cfg)
    audit = require_checkpoint(output / f'global_step_{cfg.trainer.ead_verify_stop_step}', 8)
    (output / f'verify-{args.phase}.json').write_text(json.dumps(audit, indent=2))
    print('Engineering phase exited successfully; inspect per-rank EMA/scheduler restore and finite update logs.')


if __name__ == '__main__':
    main()
