from importlib.resources import files
from importlib.util import find_spec
import json
import subprocess
import sys

import pytest

from ead.config import training_config


@pytest.mark.parametrize('size', ['4b', '9b'])
def test_4b_9b_share_training_contract(size):
    cfg = training_config(size, '/models/model', '/data/train.parquet', '/runs/test')
    assert cfg.actor_rollout_ref.actor.loss_agg_mode == 'seq-mean-token-mean'
    assert cfg.actor_rollout_ref.rollout.n == 8
    assert cfg.trainer.total_training_steps == 65
    assert cfg.trainer.total_epochs == 1
    assert cfg.data.seed is None
    assert cfg.actor_rollout_ref.rollout.engine_kwargs.vllm.seed == 0
    assert cfg.actor_rollout_ref.actor.data_loader_seed == 42
    assert cfg.actor_rollout_ref.actor.optim.lr_warmup_steps == 10
    assert cfg.actor_rollout_ref.actor.self_distillation.ead_enabled
    assert cfg.actor_rollout_ref.actor.self_distillation.alpha == .5
    assert cfg.actor_rollout_ref.actor.self_distillation.distillation_topk == 100
    assert cfg.actor_rollout_ref.actor.self_distillation.distillation_add_tail
    assert cfg.actor_rollout_ref.model.path == '/models/model'
    assert cfg.data.train_files == ['/data/train.parquet']
    assert cfg.trainer.default_local_dir == '/runs/test'
    assert cfg.trainer.max_actor_ckpt_to_keep is None
    assert files('ead').joinpath('configs', size + '.yaml').is_file()


def test_unknown_model_is_not_a_new_variant():
    with pytest.raises(ValueError):
        training_config('7b', 'model', 'data', 'output')


@pytest.mark.skipif(find_spec('ray') is None, reason='Requires the Linux training dependencies')
@pytest.mark.parametrize('size', ['4b', '9b'])
def test_rollout_config_instantiates_with_pinned_engine_seed(size):
    """Catch unsupported top-level fields before allocating model/GPU workers."""
    from hydra.utils import instantiate
    cfg = training_config(size, '/models/model', '/data/train.parquet', '/runs/test')
    rollout = instantiate(cfg.actor_rollout_ref.rollout, _convert_='partial')
    assert rollout.engine_kwargs['vllm']['seed'] == 0
    assert rollout.engine_kwargs['vllm']['logprobs_mode'] == 'raw_logprobs'
    assert rollout.n == 8


def test_eval_config_loads_without_training_only_hydra():
    script = '''
import importlib.abc, json, sys
class NoHydra(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'hydra' or fullname.startswith('hydra.'):
            raise ModuleNotFoundError('No hydra in the evaluation environment')
sys.meta_path.insert(0, NoHydra())
from ead.config import evaluation_config
print(json.dumps(evaluation_config()))
'''
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['runtime']['vllm'] == '0.28.0'
